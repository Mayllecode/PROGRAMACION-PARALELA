@echo off
REM Prueba esta PC sola: la GPU debe dar lo mismo que la CPU.
cd /d C:\sismo
hostname
nvidia-smi --query-gpu=name,driver_version --format=csv
mpiexec -n 1 C:\sismo\sismo_mpi_cuda.exe --prueba
pause
