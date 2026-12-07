@echo off
chcp 65001 > nul
rem ===========================================================================
rem medir_cluster.bat -- S14 en el CLUSTER: escalabilidad fuerte y debil con
rem 1, 2, 3... PCs (una GPU por PC). Va en C:\sismo, al lado de cluster.txt.
rem Instrucciones completas: docs\GUIA_S14_METRICAS.md (seccion "El cluster").
rem
rem ANTES, en TODAS las PCs: Tailscale conectado, C:\sismo con el mismo
rem sismo_mpi_cuda.exe, firewall abierto y "smpd -d" abierto como oso.
rem En ESTA PC: correr desde una ventana de oso:
rem     runas /user:%COMPUTERNAME%\oso cmd      y ahi:  C:\sismo\medir_cluster.bat
rem
rem   medir_cluster.bat         fuerte (32 sismos) y debil (16 por GPU) con 1..N PCs,
rem                             5 repeticiones (con 2 PCs ~4 min, con 3 PCs ~6 min)
rem   medir_cluster.bat pisos   opcional: la simulacion repartida POR PISOS entre las
rem                             2 primeras PCs (mide de verdad el costo de la red;
rem                             necesita bench_sim_mpi.exe en C:\sismo de las 2 PCs)
rem
rem Las PCs salen de cluster.txt (la misma lista que usa el VISUAL, tecla C).
rem Resultados: C:\sismo\resultados_cluster.csv (el mismo archivo del VISUAL).
rem Despues, en la PC del proyecto:  medir_s14.bat figuras
rem ===========================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "REPS=5"
set "NH=0"
set "MASK="
set "PROG=%CD%\sismo_mpi_cuda.exe"
if not exist cluster.txt ( echo Falta cluster.txt en %CD% & exit /b 1 )
for /f "usebackq tokens=1,2,3" %%a in ("cluster.txt") do (
  if /i "%%a"=="host" (
    set /a NH+=1
    set "H!NH!=%%b"
  )
  if /i "%%a"=="netmask" set "MASK=%%b"
  if /i "%%a"=="programa" set "PROG=%%b"
)
if %NH% LSS 1 ( echo cluster.txt no tiene ninguna linea "host" & exit /b 1 )
set "ENVS="
if defined MASK set "ENVS=-env MPICH_NETMASK %MASK%"
set "CSV=%CD%\resultados_cluster.csv"
set "TMPF=%CD%\medir_ultimo.txt"
whoami | findstr /i "\\oso" >nul || echo OJO: esta ventana no es de oso; con varias PCs MPI dara "SMPD Manager error 5".

echo PCs en cluster.txt (la primera es esta, rank 0):
for /l %%i in (1,1,%NH%) do echo   %%i. !H%%i!
echo Programa: %PROG%
echo.

if /i "%~1"=="pisos" goto :pisos

rem ---- 1) que todos los nodos respondan y su GPU de lo mismo que la CPU ----
set "LISTA="
for /l %%i in (1,1,%NH%) do set "LISTA=!LISTA! !H%%i! 1"
echo Prueba de los %NH% nodos...
mpiexec -hosts %NH%!LISTA! %ENVS% -wdir "%CD%" "%PROG%" --prueba
if errorlevel 1 (
  echo.
  echo La prueba fallo. Revisar: Tailscale, smpd -d como oso en TODAS las PCs,
  echo esta ventana abierta como oso, el mismo programa en C:\sismo y el firewall.
  exit /b 1
)

rem ---- 2) referencia: 1 PC (esta) ----
echo.
echo == 1 PC: fuerte 32 sismos y debil 16 sismos, %REPS% repeticiones ==
for /l %%r in (1,1,%REPS%) do call :correr 1 "-n 1" 32 fuerte %%r
for /l %%r in (1,1,%REPS%) do call :correr 1 "-n 1" 16 debil %%r

rem ---- 3) p = 2..N PCs (las primeras p de cluster.txt) ----
for /l %%p in (2,1,%NH%) do (
  set "LISTA="
  for /l %%i in (1,1,%%p) do set "LISTA=!LISTA! !H%%i! 1"
  set /a SD=16*%%p
  echo.
  echo == %%p PCs: fuerte 32 sismos y debil !SD! sismos, %REPS% repeticiones ==
  for /l %%r in (1,1,%REPS%) do call :correr %%p "-hosts %%p!LISTA! %ENVS%" 32 fuerte %%r
  for /l %%r in (1,1,%REPS%) do call :correr %%p "-hosts %%p!LISTA! %ENVS%" !SD! debil %%r
)
echo.
echo Listo. Resultados en %CSV%
echo En la PC del proyecto: medir_s14.bat figuras
goto :fin

:correr
rem %1 PCs, %2 opciones de mpiexec (entre comillas), %3 sismos, %4 etiqueta, %5 repeticion
mpiexec %~2 -wdir "%CD%" "%PROG%" --sismos %3 --csv "%CSV%" --etiqueta %4 > "%TMPF%" 2>&1
set "T=?"
for /f "tokens=3" %%t in ('findstr /c:"TIEMPO TOTAL" "%TMPF%"') do set "T=%%t"
set "H=?"
for /f "tokens=4" %%h in ('findstr /c:"Huella del resultado" "%TMPF%"') do set "H=%%h"
if "!T!"=="?" ( echo   %1 PC^(s^) %4 %3 sismos rep %5: ERROR & findstr /c:"ERROR" "%TMPF%" ) else echo   %1 PC^(s^)  %4  %3 sismos  rep %5/%REPS%: !T! s   huella !H!
exit /b 0

rem ---- opcional: simulacion por pisos entre 2 PCs ----
:pisos
if %NH% LSS 2 ( echo Hacen falta 2 PCs en cluster.txt & exit /b 1 )
if not exist "%CD%\bench_sim_mpi.exe" ( echo Falta bench_sim_mpi.exe en %CD% ^(y en la otra PC^) & exit /b 1 )
echo == Simulacion repartida por PISOS entre !H1! y !H2! ==
echo Cada paso manda el piso de frontera por la red: por eso solo 50 pasos.
mpiexec -hosts 2 !H1! 1 !H2! 1 %ENVS% -wdir "%CD%" "%CD%\bench_sim_mpi.exe" --reps 3 --pasos 50 --sismos 8 --edificios 100x400 --csv "%CD%\s11_sim_mpi_cluster.csv"
echo.
echo Resultado en %CD%\s11_sim_mpi_cluster.csv: copiarlo a results\ del proyecto
echo y correr medir_s14.bat figuras (la seccion 8 usa la red medida).
goto :fin

:fin
if exist "%TMPF%" del "%TMPF%"
endlocal
