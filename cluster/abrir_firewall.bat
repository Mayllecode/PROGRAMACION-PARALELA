@echo off
REM abrir_firewall.bat -- EJECUTAR COMO ADMINISTRADOR en CADA PC del cluster.
REM Deja entrar las conexiones MPI al programa C:\sismo\sismo_mpi_cuda.exe
REM (smpd, mpiexec y ping ya tienen sus reglas "MPI-cluster" del trabajo del LLM;
REM  si no estan, tambien se crean aqui).
net session >nul 2>&1 || (echo ERROR: abre la consola como administrador. & pause & exit /b 1)
netsh advfirewall firewall add rule name="MPI-sismo programa" dir=in action=allow enable=yes profile=any program="C:\sismo\sismo_mpi_cuda.exe"
REM S14 (opcional, medir_cluster.bat pisos): la simulacion repartida por pisos
netsh advfirewall firewall show rule name="MPI-sismo pisos" >nul 2>&1 || netsh advfirewall firewall add rule name="MPI-sismo pisos" dir=in action=allow enable=yes profile=any program="C:\sismo\bench_sim_mpi.exe"
netsh advfirewall firewall show rule name="MPI-cluster smpd" >nul 2>&1 || netsh advfirewall firewall add rule name="MPI-cluster smpd" dir=in action=allow enable=yes profile=any program="C:\Program Files\Microsoft MPI\Bin\smpd.exe"
netsh advfirewall firewall show rule name="MPI-cluster mpiexec" >nul 2>&1 || netsh advfirewall firewall add rule name="MPI-cluster mpiexec" dir=in action=allow enable=yes profile=any program="C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
netsh advfirewall firewall show rule name="MPI-cluster ping" >nul 2>&1 || netsh advfirewall firewall add rule name="MPI-cluster ping" dir=in action=allow enable=yes profile=any protocol=icmpv4:8,any
echo.
netsh advfirewall firewall show rule name=all | findstr /C:"MPI-sismo" /C:"MPI-cluster"
pause
