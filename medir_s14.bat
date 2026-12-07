@echo off
chcp 65001 > nul
rem ===========================================================================
rem medir_s14.bat -- Semana 14: TODAS las mediciones que se hacen en 1 PC.
rem Instrucciones completas: docs\GUIA_S14_METRICAS.md
rem
rem   medir_s14.bat            = medir_s14.bat todo (unos 35-40 minutos)
rem   medir_s14.bat verificar  pruebas antes de medir (CUDA, MPI con 1/4/9/16, huellas)
rem   medir_s14.bat gpu        1 GPU: 4 edificios, 8/16/32/64 sismos, 2 procesos en 1 GPU (~7 min)
rem   medir_s14.bat cpu        secuencial y OpenMP con los mismos edificios (~20 min)
rem   medir_s14.bat mpi        Cannon y SUMMA (P = 1, 4, 9, 16) y simulacion por pisos (~6 min)
rem   medir_s14.bat cusparse   S12: kernel propio vs cuSPARSE y copias CPU-GPU (~1 min)
rem   medir_s14.bat figuras    junta todo: results\figuras\1x_*.png y results\S14_METRICAS.md
rem
rem Antes: compilar_cuda.bat y compilar_mpi.bat. Mientras mide, no usar la PC
rem (cerrar juegos, videos, el VISUAL): todo lo que corra al lado ensucia los tiempos.
rem Los CSV se AGREGAN: si se corre dos veces, la mediana usa todas las repeticiones.
rem ===========================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PC=%COMPUTERNAME%"
set "REPS=5"
set "HL=%NUMBER_OF_PROCESSORS%"
set /a HF=HL/2
if not exist results mkdir results
set "LOG=results\s14_log_%PC%.txt"
set "TMPF=results\s14_ultimo.txt"

set "QUE=%~1"
if "%QUE%"=="" set "QUE=todo"
if /i "%QUE%"=="todo" goto :todo
if /i "%QUE%"=="verificar" ( call :verificar & goto :fin )
if /i "%QUE%"=="gpu" ( call :gpu & goto :fin )
if /i "%QUE%"=="cpu" ( call :cpu & goto :fin )
if /i "%QUE%"=="mpi" ( call :mpi & goto :fin )
if /i "%QUE%"=="cusparse" ( call :cusparse & goto :fin )
if /i "%QUE%"=="figuras" ( call :figuras & goto :fin )
echo Opcion desconocida: %QUE%   (todo, verificar, gpu, cpu, mpi, cusparse, figuras)
exit /b 1

:todo
echo Inicio: %DATE% %TIME%
call :verificar
if errorlevel 1 ( echo. & echo La verificacion fallo: no se mide nada. Ver %LOG% & exit /b 1 )
call :gpu
call :cpu
call :mpi
call :cusparse
call :figuras
echo Fin: %DATE% %TIME%
goto :fin

rem ---------------------------------------------------------------------------
:verificar
echo.
echo ==== 1. Verificacion: no se mide nada que no de el resultado correcto ====
for %%F in (build\test_cuda.exe build\sismo_mpi_cuda.exe build\test_mpi.exe build\sismo_cpu.exe) do (
  if not exist %%F ( echo   Falta %%F: correr compilar_cuda.bat y compilar_mpi.bat & exit /b 1 )
)
build\test_cuda.exe > "%LOG%" 2>&1
if errorlevel 1 ( echo   test_cuda: FALLA & exit /b 1 )
echo   test_cuda: GPU identica al secuencial, OK
for %%P in (1 4 9 16) do (
  mpiexec -n %%P build\test_mpi.exe >> "%LOG%" 2>&1
  if errorlevel 1 ( echo   test_mpi con %%P procesos: FALLA & exit /b 1 )
  echo   test_mpi con %%P procesos: Cannon, SUMMA y simulacion por pisos OK
)
build\sismo_cpu.exe --pisos 20 --vanos 50 --sismos 32 --hilos 0,%HF% --huella 45291B86F659197C >> "%LOG%" 2>&1
if errorlevel 1 ( echo   CPU: la huella NO coincide con la de la GPU & exit /b 1 )
mpiexec -n 1 build\sismo_mpi_cuda.exe --pisos 20 --vanos 50 --sismos 32 > "%TMPF%" 2>&1
findstr /c:"45291B86F659197C" "%TMPF%" >nul
if errorlevel 1 ( echo   GPU: la huella cambio & exit /b 1 )
echo   Huella CPU = huella GPU = 45291B86F659197C (mismos numeros bit a bit), OK
exit /b 0

rem ---------------------------------------------------------------------------
:gpu
echo.
echo ==== 2. GPU en esta PC (%REPS% repeticiones) ====
set "CSV=results\s14_gpu_%PC%.csv"
for %%E in (20x50 50x200 100x400 200x800) do (
  for /f "tokens=1,2 delims=x" %%a in ("%%E") do (
    for /l %%r in (1,1,%REPS%) do call :una_gpu 1 %%a %%b 32 1PC_1GPU %%r
  )
)
rem 16 sismos = la escalabilidad debil con 1 GPU; 8 y 64 = el tiempo crece lineal con los sismos
for %%S in (8 16 64) do (
  for /l %%r in (1,1,%REPS%) do call :una_gpu 1 200 800 %%S 1PC_1GPU %%r
)
for /l %%r in (1,1,%REPS%) do call :una_gpu 2 200 800 32 1PC_2procesos_1GPU %%r
exit /b 0

:una_gpu
rem %1 procesos, %2 pisos, %3 vanos, %4 sismos, %5 etiqueta, %6 repeticion
mpiexec -n %1 build\sismo_mpi_cuda.exe --pisos %2 --vanos %3 --sismos %4 --csv "%CSV%" --etiqueta %5 > "%TMPF%" 2>&1
type "%TMPF%" >> "%LOG%"
set "T=?"
for /f "tokens=3" %%t in ('findstr /c:"TIEMPO TOTAL" "%TMPF%"') do set "T=%%t"
echo   %5  %2 x %3  %4 sismos  rep %6/%REPS%: !T! s
exit /b 0

rem ---------------------------------------------------------------------------
:cpu
echo.
echo ==== 3. CPU: secuencial y OpenMP con %HF% y %HL% hilos ====
set "CSV=results\s14_cpu_%PC%.csv"
for %%E in (20x50 50x200 100x400) do (
  for /f "tokens=1,2 delims=x" %%a in ("%%E") do (
    build\sismo_cpu.exe --pisos %%a --vanos %%b --sismos 32 --hilos 0,%HF%,%HL% --reps %REPS% --csv "%CSV%" | findstr /v /c:"====="
  )
)
echo   Edificio gigante: el secuencial tarda unos 2.5 min por corrida, 3 repeticiones...
build\sismo_cpu.exe --pisos 200 --vanos 800 --sismos 32 --hilos 0,%HF% --reps 3 --csv "%CSV%" --huella 77F368DAB0E8D948 | findstr /v /c:"====="
exit /b 0

rem ---------------------------------------------------------------------------
:mpi
echo.
echo ==== 4. MPI en CPU: Cannon y SUMMA (S9-S10) ====
for %%P in (1 4 9 16) do (
  mpiexec -n %%P build\bench_mpi.exe --reps %REPS% --n 600,1200,1800 --csv "results\s9_mpi_%PC%.csv"
)
echo.
echo ==== 5. Simulacion repartida por pisos (S11) y con solapamiento (S13) ====
for %%P in (1 2 3 4 6 8 12 16) do (
  if %%P LEQ %HL% mpiexec -n %%P build\bench_sim_mpi.exe --reps %REPS% --pasos 400 --sismos 32 --edificios 20x50,50x200,100x400 --csv "results\s11_sim_mpi_%PC%.csv"
)
exit /b 0

rem ---------------------------------------------------------------------------
:cusparse
echo.
echo ==== 6. S12: kernel propio vs cuSPARSE ====
if not exist build\bench_cusparse.exe ( echo   Se salta: falta build\bench_cusparse.exe, ver docs\GUIA_S14_METRICAS.md & exit /b 0 )
rem la DLL de cuSPARSE: la del CUDA Toolkit o la copia de ..\_cusparse\bin
set "PATH=%~dp0..\_cusparse\bin;%PATH%"
build\bench_cusparse.exe --reps %REPS% --csv "results\s12_cusparse_%PC%.csv"
exit /b 0

rem ---------------------------------------------------------------------------
:figuras
echo.
echo ==== 7. Metricas y figuras ====
if exist C:\sismo\resultados_cluster.csv (
  copy /y C:\sismo\resultados_cluster.csv results\s14_cluster.csv >nul
  echo   Copiado C:\sismo\resultados_cluster.csv: pruebas del VISUAL y de medir_cluster.bat
)
python scripts\metricas_s14.py
echo   Tablas: results\S14_METRICAS.md
exit /b 0

:fin
if exist "%TMPF%" del "%TMPF%"
endlocal
