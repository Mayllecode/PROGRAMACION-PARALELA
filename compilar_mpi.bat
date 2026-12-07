@echo off
chcp 65001 > nul
rem ===========================================================================
rem compilar_mpi.bat -- Semanas 9 a 11 (MPI en CPU) y la escalera de S14.
rem
rem   build\test_mpi.exe       pruebas: Cannon, SUMMA y simulacion por pisos
rem   build\bench_mpi.exe      mide Cannon vs SUMMA (tiempo, bytes, mensajes)
rem   build\bench_sim_mpi.exe  mide la simulacion repartida por pisos
rem   build\sismo_cpu.exe      el edificio de la demo en CPU: secuencial y OpenMP
rem
rem Usa gcc (WinLibs) con las MISMAS banderas que S5-S8 (-O2 -std=c11), para
rem que los tiempos se puedan comparar, y el SDK de MS-MPI. -static: los .exe
rem no necesitan las DLL de gcc (se pueden copiar a otra PC del cluster).
rem
rem Uso: compilar_mpi.bat
rem ===========================================================================
setlocal
cd /d "%~dp0"
set "MPI_INC=C:\Program Files (x86)\Microsoft SDKs\MPI\Include"
set "MPI_LIB=C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64"
where gcc >nul 2>nul || (echo ERROR: no se encuentra gcc ^(WinLibs^) en el PATH & exit /b 1)
if not exist "%MPI_INC%\mpi.h" (echo ERROR: falta el SDK de MS-MPI en "%MPI_INC%" & exit /b 1)
if not exist build mkdir build

set "CFLAGS=-O2 -std=c11 -Wall -Wextra -D_POSIX_C_SOURCE=200809L -Iinclude -static"
set "LIB_C=src\matrix.c src\generators.c src\seq.c src\verify.c src\timer.c src\building.c src\ground_motion.c src\sim.c"
set "MPI_C=src\mpi\matmul_mpi.c src\mpi\sim_mpi.c"
set "MPI_FLAGS=-I"%MPI_INC%" -L"%MPI_LIB%" -lmsmpi"

echo [1/4] build\test_mpi.exe
gcc %CFLAGS% tests\test_mpi.c %MPI_C% %LIB_C% %MPI_FLAGS% -lm -o build\test_mpi.exe || exit /b 1

echo [2/4] build\bench_mpi.exe
gcc %CFLAGS% bench\bench_mpi.c %MPI_C% %LIB_C% %MPI_FLAGS% -lm -o build\bench_mpi.exe || exit /b 1

echo [3/4] build\bench_sim_mpi.exe
gcc %CFLAGS% bench\bench_sim_mpi.c %MPI_C% %LIB_C% %MPI_FLAGS% -lm -o build\bench_sim_mpi.exe || exit /b 1

echo [4/4] build\sismo_cpu.exe
gcc %CFLAGS% -fopenmp apps\sismo_cpu.c src\omp\matmul_omp.c src\omp\sim_omp.c %LIB_C% -lm -o build\sismo_cpu.exe || exit /b 1

echo.
echo Compilacion OK. Pruebas:  mpiexec -n 4 build\test_mpi.exe   (y con 1, 9, 16)
endlocal
