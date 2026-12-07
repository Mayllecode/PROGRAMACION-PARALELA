# cluster/ · Lo que va en `C:\sismo` de cada PC del clúster

El programa MPI + CUDA tiene que estar en **la misma ruta** en todas las PCs: `C:\sismo`.
En esa carpeta van estos archivos y los programas compilados (`build\sismo_mpi_cuda.exe`,
`build\bench_sim_mpi.exe`; en la PC principal también `build\sismo_visual.exe` y
`build\sismo_cuda.dll` para el VISUAL).

| Archivo | Para qué |
|---|---|
| `abrir_firewall.bat` | deja entrar las conexiones MPI a los programas (como administrador, una vez) |
| `cerrar_firewall.bat` | quita esas reglas al terminar el curso |
| `probar_nodo.bat` | prueba esta PC sola: su GPU debe dar lo mismo que la CPU |
| `cluster.txt` | la lista de PCs (la primera es la principal, donde corre el rank 0) |
| `VISUAL_CLUSTER.bat` | abre el VISUAL desde la ventana de la cuenta `oso` |
| `medir_cluster.bat` | S14: mide 1, 2, 3… PCs, 5 repeticiones (ver `docs/GUIA_S14_METRICAS.md`) |

## Preparar una PC nueva como nodo

Requisito: GPU NVIDIA (GTX 10xx o más nueva).

1. **Copiar** los archivos de arriba y los programas a `C:\sismo` (si ya existía, reemplazar).
2. **Verificar** en una consola normal:
   - `nvidia-smi` → la GPU y el driver (si el driver es menor que 576, actualizarlo).
   - `mpiexec -?` → MS-MPI instalado. Si no: `winget install Microsoft.msmpi` y abrir otra consola.
   - Tailscale instalado y en **la misma red** que la PC principal (hay que invitar a la cuenta).
     `tailscale status` debe listar la PC principal, `tailscale ip -4` da la IP de esta PC y
     un `ping` a la PC principal debe responder.
3. **Cuenta y Kerberos** (consola como administrador):
   - `net user oso` → si no existe: `net user oso <contraseña del grupo> /add`
     (la misma contraseña en todas las PCs).
   - `setx MPIEXEC_DISABLE_KERB 2 /M` si `reg query "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" /v MPIEXEC_DISABLE_KERB` no da 2.
4. **Firewall:** clic derecho en `C:\sismo\abrir_firewall.bat` → Ejecutar como administrador.
   Debe listar "MPI-sismo programa", "MPI-sismo pisos" y las "MPI-cluster".
5. **Prueba:** doble clic en `C:\sismo\probar_nodo.bat`. Debe terminar con
   `prueba OK (identico al secuencial)` y `TODOS LOS NODOS OK`.
6. **Antes de correr:** abrir una consola como `oso` (`runas /user:%COMPUTERNAME%\oso cmd`) y en
   ella `smpd -d`. Dejarla abierta, con Tailscale conectado y la PC sin suspenderse.

## En la PC principal

1. Agregar la IP de Tailscale del nodo nuevo en `C:\sismo\cluster.txt`: `host 100.x.y.z 1`.
2. Ventana A como `oso`: `smpd -d`. Ventana B como `oso`: `C:\sismo\medir_cluster.bat`.
3. En la carpeta del proyecto: `medir_s14.bat figuras`.

## Al terminar el curso

En cada PC, como administrador: `cerrar_firewall.bat`, `net user oso /delete` y borrar la
variable `MPIEXEC_DISABLE_KERB`.
