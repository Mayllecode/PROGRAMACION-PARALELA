@echo off
chcp 65001 > nul
rem ===========================================================================
rem compilar_cuda.bat -- Semanas 12-13: compila la parte CUDA y MPI + CUDA.
rem
rem   build\test_cuda.exe       pruebas: GPU identica al secuencial
rem   build\sismo_mpi_cuda.exe  el simulador repartido entre PCs (MPI + CUDA)
rem   build\sismo_cuda.dll      el motor CUDA que usa el VISUAL
rem   build\bench_cusparse.exe S12: nuestro K*U contra cuSPARSE y las copias CPU-GPU
rem
rem Necesita (solo en la PC que compila): CUDA 12.x, Visual Studio 2022
rem (C++) y el SDK de MS-MPI. Las otras PCs del cluster solo necesitan el
rem driver NVIDIA y MS-MPI: el .exe ya trae el codigo de GPU adentro.
rem
rem Se compila para varias generaciones de GPU, asi el MISMO .exe sirve en
rem todas las PCs aunque tengan tarjetas distintas:
rem   sm_61 GTX 10xx | sm_75 GTX 16xx / RTX 20xx | sm_86 RTX 30xx | sm_89 RTX 40xx
rem   + PTX compute_89 (GPUs mas nuevas: el driver lo traduce al ejecutar)
rem
rem -fmad=false: sin FMA, para que la GPU de EXACTAMENTE lo mismo que la CPU.
rem
rem Uso:  compilar_cuda.bat          (todo, unos minutos)
rem       compilar_cuda.bat rapido   (solo sm_75: para probar en esta PC)
rem ===========================================================================
setlocal
cd /d "%~dp0"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "MPI_INC=C:\Program Files (x86)\Microsoft SDKs\MPI\Include"
set "MPI_LIB=C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64"
call "%VCVARS%" >nul || (echo ERROR: no se encontro vcvars64.bat de Visual Studio 2022 & exit /b 1)
if not exist build mkdir build

if /i "%1"=="rapido" (
  set "ARCH=-gencode arch=compute_75,code=sm_75"
) else (
  set "ARCH=-gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89"
)
set "NVFLAGS=-O3 -fmad=false -Wno-deprecated-gpu-targets -Iinclude -Xcompiler /utf-8,/wd4996"
set "LIB_C=src\matrix.c src\generators.c src\seq.c src\verify.c src\timer.c src\building.c src\ground_motion.c src\sim.c"

echo [1/4] build\test_cuda.exe
nvcc %NVFLAGS% %ARCH% tests\test_cuda.cu src\cuda\gpu_sim.cu src\cuda\sim_cuda.cu %LIB_C% -o build\test_cuda.exe || exit /b 1

echo [2/4] build\sismo_mpi_cuda.exe
nvcc %NVFLAGS% %ARCH% -I"%MPI_INC%" apps\sismo_mpi_cuda.cu src\cuda\gpu_sim.cu %LIB_C% -L"%MPI_LIB%" -lmsmpi -o build\sismo_mpi_cuda.exe || exit /b 1

echo [3/4] build\sismo_cuda.dll
nvcc %NVFLAGS% %ARCH% -DPAR_CUDA_DLL --shared src\cuda\gpu_sim.cu -o build\sismo_cuda.dll || exit /b 1

rem cuSPARSE: el del CUDA Toolkit si se instalo ese componente; si no, la copia
rem de ..\_cusparse (paquete oficial de NVIDIA, ver docs\GUIA_S14_METRICAS.md)
echo [4/4] build\bench_cusparse.exe
set "CUSP="
if exist "%CUDA_PATH%\include\cusparse.h" set "CUSP=-lcusparse"
if not defined CUSP if exist "%~dp0..\_cusparse\lib\x64\cusparse.lib" set "CUSP=-I"%~dp0..\_cusparse\include" -L"%~dp0..\_cusparse\lib\x64" -lcusparse"
if not defined CUSP (
  echo       se salta: no se encontro cuSPARSE ^(ver docs\GUIA_S14_METRICAS.md^)
) else (
  nvcc %NVFLAGS% %ARCH% bench\bench_cusparse.cu src\matrix.c src\generators.c src\seq.c src\verify.c src\timer.c src\building.c %CUSP% -o build\bench_cusparse.exe || exit /b 1
)

del /q build\*.exp build\*.lib 2>nul
echo.
echo Compilacion OK. Pruebas:  build\test_cuda.exe
endlocal
