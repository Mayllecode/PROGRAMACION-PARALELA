@echo off
chcp 65001 > nul
color 0F
REM Abrir DESDE la ventana de oso (runas /user:%COMPUTERNAME%\oso cmd), con smpd -d corriendo en las 2 PCs.
REM Maximiza la ventana antes. Tecla C = panel MPI + CUDA.
cd /d C:\sismo
sismo_visual.exe
