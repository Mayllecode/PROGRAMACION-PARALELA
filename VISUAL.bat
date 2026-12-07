@echo off
chcp 65001 > nul
color 0F
rem SISMO PARALELO: el edificio animado + la carrera Secuencial vs OpenMP vs Go.
rem Si no existe build\sismo_visual.exe, lo compila (necesita Go y gcc de WinLibs).
cd /d "%~dp0"
rem Motor CUDA (S12-S13): si falta la DLL, se compila (necesita CUDA + Visual Studio).
rem Sin GPU el VISUAL funciona igual con los otros 3 motores.
if not exist build\sismo_cuda.dll if exist "%~dp0compilar_cuda.bat" call "%~dp0compilar_cuda.bat" rapido
if not exist build\sismo_visual.exe (
  echo Compilando el programa visual...
  set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin;C:\Program Files\Go\bin;%PATH%"
  set CGO_ENABLED=1
  pushd visual
  go build -ldflags "-extldflags=-static" -o ..\build\sismo_visual.exe .
  popd
)
build\sismo_visual.exe
