@echo off
REM Ejecutar como administrador DESPUES de la exposicion.
netsh advfirewall firewall delete rule name="MPI-sismo programa"
netsh advfirewall firewall delete rule name="MPI-sismo pisos"
pause
