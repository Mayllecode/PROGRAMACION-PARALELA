// cluster.go — Tecla [C]: MPI + CUDA en VARIAS PCs con GPU.
//
// El VISUAL no calcula esto él mismo: lanza mpiexec con el programa
// sismo_mpi_cuda.exe (apps/sismo_mpi_cuda.cu) y lee lo que va imprimiendo
// cada proceso (las líneas @@...) para dibujar en vivo qué PC y qué GPU
// calcula qué sismos, cuánto lleva y cuánto tardó.
//
// Tres configuraciones, con EXACTAMENTE el mismo trabajo:
//
//	[1] 1 PC · 1 GPU            mpiexec -n 1 ...      la referencia
//	[2] 1 PC · 2 procesos       mpiexec -n 2 ...      2 procesos, pero 1 sola GPU
//	[3] 2 PCs · 2 GPUs          mpiexec -hosts 2 PC1 1 PC2 1 ...   (cluster.txt)
//
// La [2] está para mostrar que lo que acelera es tener OTRA GPU, no más
// procesos: dos procesos en la misma tarjeta se la reparten y tardan igual.
package main

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---------------- configuración: cluster.txt ----------------

type HostCluster struct {
	Nombre   string
	Procesos int
}

type ConfigCluster struct {
	Hosts    []HostCluster
	Netmask  string
	Programa string // sismo_mpi_cuda.exe: la MISMA ruta en todas las PCs
	Mpiexec  string
	Origen   string
}

func dirExe() string {
	p, err := os.Executable()
	if err != nil {
		return "."
	}
	return filepath.Dir(p)
}

// cargarConfigCluster lee cluster.txt (junto al .exe o en C:\sismo)
func cargarConfigCluster() *ConfigCluster {
	c := &ConfigCluster{}
	for _, r := range []string{filepath.Join(dirExe(), "cluster.txt"), `C:\sismo\cluster.txt`} {
		datos, err := os.ReadFile(r)
		if err != nil {
			continue
		}
		c.Origen = r
		for _, ln := range strings.Split(string(datos), "\n") {
			ln = strings.TrimSpace(ln)
			if ln == "" || strings.HasPrefix(ln, "#") {
				continue
			}
			f := strings.Fields(ln)
			resto := strings.TrimSpace(ln[len(f[0]):])
			switch strings.ToLower(f[0]) {
			case "host":
				if len(f) >= 2 {
					p := 1
					if len(f) >= 3 {
						p, _ = strconv.Atoi(f[2])
					}
					c.Hosts = append(c.Hosts, HostCluster{f[1], max(1, p)})
				}
			case "netmask":
				c.Netmask = resto
			case "programa":
				c.Programa = resto
			case "mpiexec":
				c.Mpiexec = resto
			}
		}
		break
	}
	if c.Programa == "" {
		c.Programa = filepath.Join(dirExe(), "sismo_mpi_cuda.exe")
	}
	if c.Mpiexec == "" {
		if p, err := exec.LookPath("mpiexec"); err == nil {
			c.Mpiexec = p
		} else if b := os.Getenv("MSMPI_BIN"); b != "" {
			c.Mpiexec = filepath.Join(b, "mpiexec.exe")
		} else {
			c.Mpiexec = `C:\Program Files\Microsoft MPI\Bin\mpiexec.exe`
		}
	}
	return c
}

// ---------------- una corrida de mpiexec ----------------

const (
	cUnaGPU = iota
	cDosProc
	cCluster
)

const (
	estCorriendo = iota + 1
	estLista
	estError
)

type NodoVivo struct {
	Rank, S0, S1, Dev  int
	Comparte, Listo    bool
	Host, GPU          string
	Hecho, Total       int
	TPrep, TSubir      float64
	TGPU, TBajar, TCal float64
}

type Corrida struct {
	Tipo, Estado int
	Nombre       string
	IEdif        int
	Sismos       int
	Inicio       time.Time
	Dur          float64 // segundos desde que se lanzó mpiexec (mientras corre)
	P, PCs       int
	Pasos        int
	Nodos        []*NodoVivo
	TTotal       float64 // medido por el programa: de la barrera inicial al MPI_Gather
	TCalcMax     float64
	TRed         float64
	Bytes        float64
	Huella       string
	Peor, Piso   int
	DerivaPeor   float64
	TCPU         float64
	Err          string
	Log          []string
	cmd          *exec.Cmd
}

func (c *Corrida) nodo(r int) *NodoVivo {
	for len(c.Nodos) <= r {
		c.Nodos = append(c.Nodos, &NodoVivo{Rank: len(c.Nodos)})
	}
	return c.Nodos[r]
}

// ---------------- el panel ----------------

var opcionesSismos = []int{8, 16, 32, 64, 128}

type PanelCluster struct {
	mu        sync.Mutex
	cfg       *ConfigCluster
	iEdif     int
	iSismos   int
	corr      [3]*Corrida
	actual    int
	cola      []int
	corriendo bool
	aviso     string
}

func NuevoPanelCluster() *PanelCluster {
	return &PanelCluster{cfg: cargarConfigCluster(), iEdif: len(edificios) - 1, iSismos: 2, actual: cUnaGPU}
}

func (p *PanelCluster) Sismos() int { return opcionesSismos[p.iSismos] }

func (p *PanelCluster) nombreTipo(t int) string {
	switch t {
	case cUnaGPU:
		return "1 PC · 1 GPU"
	case cDosProc:
		return "1 PC · 2 procesos, 1 GPU"
	}
	n, procs := len(p.cfg.Hosts), 0
	if n < 2 {
		return "2 PCs · 2 GPUs (clúster)"
	}
	for _, h := range p.cfg.Hosts {
		procs += h.Procesos
	}
	if procs == n {
		return fmt.Sprintf("%d PCs · %d GPUs (clúster)", n, n)
	}
	return fmt.Sprintf("%d PCs · %d procesos (clúster)", n, procs)
}

// programaLocal: el .exe para las corridas en esta PC
func (p *PanelCluster) programaLocal() string {
	if _, err := os.Stat(p.cfg.Programa); err == nil {
		return p.cfg.Programa
	}
	return filepath.Join(dirExe(), "sismo_mpi_cuda.exe")
}

// args de mpiexec y carpeta desde donde se lanza
func (p *PanelCluster) args(t int) ([]string, string) {
	ed := edificios[p.iEdif]
	etiqueta := []string{"1PC_1GPU", "1PC_2procesos_1GPU", "cluster"}[t]
	comunes := []string{"--pisos", strconv.Itoa(ed.pisos), "--vanos", strconv.Itoa(ed.vanos),
		"--sismos", strconv.Itoa(p.Sismos()), "--csv", "resultados_cluster.csv", "--etiqueta", etiqueta}
	if t == cUnaGPU {
		comunes = append(comunes, "--estimar-cpu")
	}
	if t != cCluster {
		// local: se lanza desde la carpeta del .exe con nombres relativos (sin espacios)
		prog := p.programaLocal()
		n := "1"
		if t == cDosProc {
			n = "2"
		}
		return append([]string{"-n", n, filepath.Base(prog)}, comunes...), filepath.Dir(prog)
	}
	a := []string{"-hosts", strconv.Itoa(len(p.cfg.Hosts))}
	for _, h := range p.cfg.Hosts {
		a = append(a, h.Nombre, strconv.Itoa(h.Procesos))
	}
	if p.cfg.Netmask != "" {
		a = append(a, "-env", "MPICH_NETMASK", p.cfg.Netmask)
	}
	a = append(a, "-wdir", filepath.Dir(p.cfg.Programa), p.cfg.Programa)
	return append(a, comunes...), dirExe()
}

func (p *PanelCluster) Corriendo() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.corriendo
}

// Lanzar una configuración (si no hay otra corriendo)
func (p *PanelCluster) Lanzar(t int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.lanzar(t)
}

func (p *PanelCluster) lanzar(t int) {
	if p.corriendo {
		return
	}
	p.aviso = ""
	if t == cCluster && len(p.cfg.Hosts) < 2 {
		p.aviso = "Para [3] hace falta cluster.txt con 2 o más PCs (ver docs/GUIA_S12_MPI_CUDA.md)."
		p.cola = nil
		return
	}
	c := &Corrida{Tipo: t, Estado: estCorriendo, Nombre: p.nombreTipo(t), IEdif: p.iEdif, Sismos: p.Sismos(), Inicio: time.Now()}
	p.corr[t] = c
	p.actual = t
	p.corriendo = true
	go p.correr(c)
}

// TodasEnOrden: [A] = 1, 2 y 3 (la 3 solo si hay clúster)
func (p *PanelCluster) TodasEnOrden() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.corriendo {
		return
	}
	p.cola = []int{cDosProc}
	if len(p.cfg.Hosts) >= 2 {
		p.cola = append(p.cola, cCluster)
	}
	p.lanzar(cUnaGPU)
}

func (p *PanelCluster) Cancelar() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cola = nil
	if c := p.corr[p.actual]; p.corriendo && c != nil && c.cmd != nil && c.cmd.Process != nil {
		c.Err = "cancelado con [X]"
		c.cmd.Process.Kill()
	}
}

// Cambiar el trabajo borra los resultados: con otro trabajo no se pueden comparar
func (p *PanelCluster) CambiarEdificio() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.corriendo {
		p.iEdif = (p.iEdif + 1) % len(edificios)
		p.corr = [3]*Corrida{}
	}
}

func (p *PanelCluster) CambiarSismos(d int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.corriendo {
		p.iSismos = max(0, min(len(opcionesSismos)-1, p.iSismos+d))
		p.corr = [3]*Corrida{}
	}
}

func (p *PanelCluster) correr(c *Corrida) {
	args, dir := p.args(c.Tipo)
	cmd := exec.Command(p.cfg.Mpiexec, args...)
	cmd.Dir = dir
	ocultarVentana(cmd)
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	err := cmd.Start()
	if err == nil {
		p.mu.Lock()
		c.cmd = cmd
		p.mu.Unlock()
		listo := make(chan struct{})
		go func() {
			sc := bufio.NewScanner(pr)
			sc.Buffer(make([]byte, 64*1024), 1<<20)
			for sc.Scan() {
				p.linea(c, sc.Text())
			}
			io.Copy(io.Discard, pr)
			close(listo)
		}()
		err = cmd.Wait()
		pw.Close()
		<-listo
	} else {
		pw.Close()
		err = fmt.Errorf("no se pudo ejecutar %s: %v", p.cfg.Mpiexec, err)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	c.Dur = time.Since(c.Inicio).Seconds()
	if err == nil && c.TTotal > 0 {
		c.Estado = estLista
	} else {
		c.Estado = estError
		if c.Err == "" {
			c.Err = "mpiexec terminó sin resultado"
			if err != nil {
				c.Err = err.Error()
			}
		}
		p.cola = nil
	}
	p.corriendo = false
	if len(p.cola) > 0 {
		t := p.cola[0]
		p.cola = p.cola[1:]
		p.lanzar(t)
	}
}

func atoi(s string) int       { v, _ := strconv.Atoi(s); return v }
func atof(s string) float64   { v, _ := strconv.ParseFloat(s, 64); return v }
func hostGPU(s string, k int) (string, string) {
	partes := strings.SplitN(s, " ", k+1)
	if len(partes) <= k {
		return "?", "?"
	}
	hg := strings.SplitN(partes[k], "|", 2)
	if len(hg) < 2 {
		return hg[0], "?"
	}
	return hg[0], hg[1]
}

// linea: interpreta lo que imprime sismo_mpi_cuda.exe
func (p *PanelCluster) linea(c *Corrida, s string) {
	s = strings.TrimRight(s, "\r")
	p.mu.Lock()
	defer p.mu.Unlock()
	if !strings.HasPrefix(s, "@@") {
		if strings.TrimSpace(s) != "" {
			c.Log = append(c.Log, s)
			if len(c.Log) > 12 {
				c.Log = c.Log[1:]
			}
		}
		return
	}
	f := strings.Fields(s)
	switch {
	case f[0] == "@@CONFIG" && len(f) >= 7:
		c.P, c.Pasos = atoi(f[1]), atoi(f[6])
		c.nodo(c.P - 1)
	case f[0] == "@@INICIO" && len(f) >= 7:
		n := c.nodo(atoi(f[1]))
		n.S0, n.S1, n.Dev, n.Comparte = atoi(f[2]), atoi(f[3]), atoi(f[4]), f[5] == "1"
		n.Host, n.GPU = hostGPU(s, 6)
		n.Total = c.Pasos
	case f[0] == "@@PROG" && len(f) >= 4:
		n := c.nodo(atoi(f[1]))
		n.Hecho, n.Total = atoi(f[2]), atoi(f[3])
	case f[0] == "@@NODO" && len(f) >= 12:
		n := c.nodo(atoi(f[1]))
		n.S0, n.S1, n.Dev, n.Comparte = atoi(f[2]), atoi(f[3]), atoi(f[4]), f[5] == "1"
		n.TPrep, n.TSubir, n.TGPU, n.TBajar, n.TCal = atof(f[6]), atof(f[7]), atof(f[8]), atof(f[9]), atof(f[10])
		n.Host, n.GPU = hostGPU(s, 11)
		n.Listo, n.Hecho = true, max(n.Total, n.Hecho)
	case f[0] == "@@FIN" && len(f) >= 12:
		c.P, c.PCs = atoi(f[1]), atoi(f[2])
		c.TTotal, c.TCalcMax, c.TRed = atof(f[3]), atof(f[4]), atof(f[6])
		c.Huella, c.Peor, c.DerivaPeor, c.Piso, c.Bytes = f[7], atoi(f[8]), atof(f[9]), atoi(f[10]), atof(f[11])
	case f[0] == "@@CPU" && len(f) >= 2:
		c.TCPU = atof(f[1])
	case f[0] == "@@ERROR" && len(f) >= 3:
		c.Err = strings.Join(f[2:], " ")
	}
}

// ---------------- dibujo ----------------

const cCUDA = 0x76B900

func gpuCorta(s string) string {
	s = strings.TrimPrefix(s, "NVIDIA ")
	return strings.TrimPrefix(s, "GeForce ")
}

func barra(frac float64, ancho int) (string, string) {
	frac = math.Max(0, math.Min(1, frac))
	lleno := int(math.Round(frac * float64(ancho)))
	return strings.Repeat("█", lleno), strings.Repeat("░", ancho-lleno)
}

func segundos(t float64) string {
	if t >= 120 {
		return fmt.Sprintf("%.1f min", t/60)
	}
	return fmt.Sprintf("%.2f s", t)
}

func (a *App) cajaCluster(l *Lienzo) {
	p := a.panel
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, c := range p.corr {
		if c != nil && c.Estado == estCorriendo {
			c.Dur = time.Since(c.Inicio).Seconds()
		}
	}
	ix, iy, iw, ih := a.cajaFlotante(l, min(l.w-2, 150), min(l.h, 44), "MPI + CUDA · EL MISMO SISMO EN VARIAS PCs CON GPU · tecla C", cCUDA)
	ed := edificios[p.iEdif]
	n := ed.pisos * (ed.vanos + 1)
	y := iy
	x := l.Texto(ix, y, "Trabajo: ", cTenue)
	x = l.Negrita(x, y, fmt.Sprintf("edificio %s %d×%d = %s nodos", ed.nombre, ed.pisos, ed.vanos, miles(n)), cTexto)
	x = l.Texto(x, y, " × ", cTenue)
	x = l.Negrita(x, y, fmt.Sprintf("%d sismos", p.Sismos()), cTexto)
	l.Texto(x, y, fmt.Sprintf(" × ~4 900 pasos → %s hilos GPU por paso", miles(n*p.Sismos())), cTenue)
	y++
	y += l.Parrafo(ix, y, iw, 2, "Reparto por SISMOS (columnas de U): cada PC arma la matriz K completa y calcula SOLO sus sismos en SU GPU. "+
		"Durante los ~4 900 pasos las PCs no se hablan; al final cada una manda un resumen por MPI_Gather (unos pocos KB).", cTexto)
	y++

	// --- el diagrama de las PCs ---
	c := p.corr[p.actual]
	alto := 7
	a.diagramaPCs(l, ix, y, iw, alto, p, c)
	y += alto + 1

	// --- la tabla de resultados ---
	a.tablaCluster(l, ix, y, iw, p)
	y += 5

	// --- conclusión y errores ---
	y += l.Parrafo(ix, y, iw, 3, "→ "+conclusionCluster(p), cTitulo)
	if c != nil && c.Estado == estError {
		msg := c.Err
		if len(c.Log) > 0 && c.Err != "cancelado con [X]" {
			msg += " · " + strings.Join(c.Log[max(0, len(c.Log)-3):], " · ")
		}
		y += l.Parrafo(ix, y, iw, 3, "✗ "+msg, cRojo)
		if c.Tipo == cCluster {
			l.Parrafo(ix, y, iw, 2, "Revisa: Tailscale conectado en las 2 PCs · smpd -d abierto (como oso) en las 2 · este VISUAL abierto desde la ventana de oso · "+
				p.cfg.Programa+" en las 2 PCs · abrir_firewall.bat.", cAmar)
		}
	} else if p.aviso != "" {
		l.Parrafo(ix, y, iw, 2, p.aviso, cAmar)
	}

	// --- configuración y teclas ---
	yb := iy + ih - 3
	hosts := make([]string, len(p.cfg.Hosts))
	for i, h := range p.cfg.Hosts {
		hosts[i] = fmt.Sprintf("%s ×%d", h.Nombre, h.Procesos)
	}
	origen := "falta cluster.txt (ver docs/GUIA_S12_MPI_CUDA.md)"
	if p.cfg.Origen != "" {
		origen = p.cfg.Origen
	}
	red := ""
	if p.cfg.Netmask != "" {
		red = " · red " + p.cfg.Netmask
	}
	l.Parrafo(ix, yb, iw, 1, "Clúster: "+strings.Join(hosts, " + ")+red+" · "+origen, cTenue)
	filas := [][][2]string{
		{{"1", p.nombreTipo(cUnaGPU)}, {"2", p.nombreTipo(cDosProc)}, {"3", p.nombreTipo(cCluster)}, {"A", "las 3 en orden"}},
		{{"E", "edificio"}, {"+/-", "sismos"}, {"X", "cancelar"}, {"C", "volver al edificio"}},
	}
	for j, f := range filas {
		x := ix
		for _, t := range f {
			x = l.Negrita(x, yb+1+j, "["+t[0]+"]", cTitulo)
			x = l.Texto(x+1, yb+1+j, t[1], cTenue) + 3
		}
	}
}

// diagramaPCs: una caja por PC, con una barra de avance por proceso (rank)
func (a *App) diagramaPCs(l *Lienzo, x0, y0, w, h int, p *PanelCluster, c *Corrida) {
	type pc struct {
		host  string
		nodos []*NodoVivo
	}
	var pcs []*pc
	if c != nil {
		for _, n := range c.Nodos {
			if n.Host == "" {
				continue
			}
			var g *pc
			for _, q := range pcs {
				if q.host == n.Host {
					g = q
				}
			}
			if g == nil {
				g = &pc{host: n.Host}
				pcs = append(pcs, g)
			}
			g.nodos = append(g.nodos, n)
		}
	}
	if len(pcs) == 0 {
		var msg string
		switch {
		case c == nil:
			msg = "Elige una configuración: [1], [2] o [3]  (o [A] para las 3 en orden). Aquí se verá cada PC y su GPU trabajando."
		case c.Estado == estCorriendo:
			msg = fmt.Sprintf("Conectando: mpiexec está arrancando los procesos en las PCs… %.1f s", c.Dur)
		default:
			msg = "No llegó ningún proceso."
		}
		l.Parrafo(x0, y0+h/2-1, w, 2, msg, cTenue)
		return
	}
	const conector = 18
	bw := (w - conector*(len(pcs)-1)) / len(pcs)
	if len(pcs) == 1 {
		bw = min(w, 72)
		x0 += (w - bw) / 2
	}
	for g, q := range pcs {
		bx := x0 + g*(bw+conector)
		gpu := gpuCorta(q.nodos[0].GPU)
		l.Caja(bx, y0, bw, h, fmt.Sprintf("PC %d · %s · %s", g+1, q.host, gpu), cCUDA)
		yy := y0 + 1
		for _, n := range q.nodos {
			if yy+1 >= y0+h-1 {
				break
			}
			x := l.Negrita(bx+2, yy, fmt.Sprintf("rank %d", n.Rank), cTexto)
			x = l.Texto(x, yy, fmt.Sprintf(" · GPU %d · sismos %d–%d (%d)", n.Dev, n.S0+1, n.S1, n.S1-n.S0), cTexto)
			if n.Comparte {
				l.Texto(x, yy, " · comparte la GPU", cAmar)
			}
			frac := 0.0
			if n.Total > 0 {
				frac = float64(n.Hecho) / float64(n.Total)
			}
			ancho := max(5, bw-22)
			ll, va := barra(frac, ancho)
			col := int32(cCUDA)
			if n.Comparte {
				col = cAmar
			}
			x = l.Texto(bx+2, yy+1, ll, col)
			x = l.Texto(x, yy+1, va, cBorde)
			if n.Listo {
				l.Negrita(x+1, yy+1, fmt.Sprintf("✓ %s GPU", segundos(n.TGPU)), cVerde)
			} else {
				l.Texto(x+1, yy+1, fmt.Sprintf("%3.0f %%", frac*100), cTexto)
			}
			yy += 2
		}
		if g < len(pcs)-1 {
			cx := bx + bw + 1
			l.Texto(cx, y0+h/2-1, "Tailscale (VPN)", cTenue)
			l.Negrita(cx, y0+h/2, "◀━━━ MPI ━━━━▶", cTitulo)
			if c.Estado == estLista {
				l.Texto(cx, y0+h/2+1, fmt.Sprintf("Gather %.1f KB", c.Bytes/1024), cTenue)
			} else {
				l.Texto(cx, y0+h/2+1, "nada viaja aún", cTenue)
			}
		}
	}
}

func (a *App) tablaCluster(l *Lienzo, x0, y0, w int, p *PanelCluster) {
	const cNom, cT, cSp = 34, 11, 10
	cVer := 20
	bw := max(10, w-cNom-cT-cSp-cVer-2)
	l.Texto(x0, y0, "CONFIGURACIÓN", cTenue)
	l.Texto(x0+cNom, y0, "TIEMPO TOTAL (más corta = mejor)", cTenue)
	l.Texto(x0+cNom+bw+1, y0, "segundos", cTenue)
	l.Texto(x0+cNom+bw+1+cT, y0, "SPEEDUP", cTenue)
	l.Texto(x0+cNom+bw+1+cT+cSp, y0, "¿MISMO RESULTADO?", cTenue)
	tmax := 0.0
	for _, c := range p.corr {
		if c != nil && c.Estado == estLista {
			tmax = math.Max(tmax, c.TTotal)
		}
	}
	ref := p.corr[cUnaGPU]
	if ref != nil && ref.Estado != estLista {
		ref = nil
	}
	colores := [3]int32{cOMP, cAmar, cCUDA}
	for t := 0; t < 3; t++ {
		y := y0 + 1 + t
		c := p.corr[t]
		marca := "  "
		if t == p.actual && c != nil {
			marca = "▶ "
		}
		x := l.Negrita(x0, y, marca+"["+strconv.Itoa(t+1)+"] ", cTitulo)
		l.Negrita(x, y, p.nombreTipo(t), colores[t])
		xb := x0 + cNom
		switch {
		case c == nil:
			l.Texto(xb, y, "— sin correr —", cTenue)
		case c.Estado == estCorriendo:
			l.Texto(xb, y, fmt.Sprintf("corriendo… %.1f s", c.Dur), cAmar)
		case c.Estado == estError:
			l.Texto(xb, y, "✗ no terminó (ver abajo)", cRojo)
		default:
			nb := max(1, int(c.TTotal/tmax*float64(bw)))
			l.Texto(xb, y, strings.Repeat("█", nb), colores[t])
			l.Texto(xb+bw+1, y, fmt.Sprintf("%.2f", c.TTotal), cTexto)
			xs, xv := xb+bw+1+cT, xb+bw+1+cT+cSp
			if ref != nil {
				sp := ref.TTotal / c.TTotal
				cs := int32(cAmar)
				if sp > 1.05 {
					cs = cVerde
				} else if sp < 0.95 {
					cs = cRojo
				}
				l.Negrita(xs, y, fmt.Sprintf("%.2f×", sp), cs)
				switch {
				case t == cUnaGPU:
					l.Texto(xv, y, "es la referencia", cTenue)
				case c.Huella == ref.Huella:
					l.Negrita(xv, y, "✓ idéntico", cVerde)
				default:
					l.Negrita(xv, y, "✗ distinto", cRojo)
				}
			} else {
				l.Texto(xs, y, "—", cTenue)
				l.Texto(xv, y, "corre [1] para comparar", cTenue)
			}
		}
	}
	if ref != nil && ref.TCPU > 0 {
		txt := fmt.Sprintf("Para comparar: el Secuencial en 1 núcleo de CPU tardaría ≈ %s (estimado) → 1 GPU es %.0f× más rápida",
			segundos(ref.TCPU), ref.TCPU/ref.TTotal)
		if c := p.corr[cCluster]; c != nil && c.Estado == estLista {
			txt += fmt.Sprintf("; el clúster, %.0f×", ref.TCPU/c.TTotal)
		}
		l.Parrafo(x0, y0+4, w, 1, txt+".", cTenue)
	}
}

func conclusionCluster(p *PanelCluster) string {
	lista := func(t int) *Corrida {
		if c := p.corr[t]; c != nil && c.Estado == estLista {
			return c
		}
		return nil
	}
	if c := p.corr[p.actual]; c != nil && c.Estado == estCorriendo {
		return fmt.Sprintf("Corriendo «%s»: cada barra es una GPU calculando sus sismos. Las PCs no se comunican hasta el final.", c.Nombre)
	}
	r1, r2, r3 := lista(cUnaGPU), lista(cDosProc), lista(cCluster)
	switch {
	case r1 != nil && r3 != nil:
		sp := r1.TTotal / r3.TTotal
		txt := ""
		if sp > 1.15 {
			txt = fmt.Sprintf("CON %d GPUs ES %.2f× MÁS RÁPIDO: cada GPU calcula su parte de los sismos al mismo tiempo, y por la red solo viaja un resumen de %.1f KB al final (%.2f s de red y espera).",
				r3.PCs, sp, r3.Bytes/1024, r3.TRed)
		} else {
			txt = fmt.Sprintf("Solo %.2f×: la red (%.2f s) se come la ganancia. Dale más trabajo a cada GPU: más sismos [+] o un edificio más grande [E].", sp, r3.TRed)
		}
		if r2 != nil {
			txt += fmt.Sprintf(" En cambio, 2 procesos en 1 sola GPU: %.2f× (se reparten la MISMA tarjeta).", r1.TTotal/r2.TTotal)
		}
		return txt
	case r1 != nil && r2 != nil:
		return fmt.Sprintf("2 procesos en 1 sola GPU: %.2f×. No mejora porque la GPU ya trabajaba al 100 %%: lo que hace falta es OTRA GPU → [3] usa la PC de tu compañero.",
			r1.TTotal/r2.TTotal)
	case r1 != nil:
		return fmt.Sprintf("1 GPU: %s. Ahora [2] (2 procesos en esta misma GPU) y [3] (2 PCs, cada una con su GPU).", segundos(r1.TTotal))
	}
	return "Pulsa [A] para correr las 3 configuraciones en orden, o [1], [2], [3] una por una. Todas hacen EXACTAMENTE el mismo trabajo."
}
