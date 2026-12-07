# Proyecto: Multiplicación de Matrices Paralelas — UNMSM
# Fase 1 (Fundamentos y modelo): versión secuencial, simulador sísmico,
# verificación y línea base T(1).
#
#   make env         -> revisa gcc, OpenMP, MPI, CUDA, Go y Python; guarda results/entorno.txt
#   make test        -> verificación del producto de matrices y del simulador (70 pruebas)
#   make validar     -> oscilador de 1 GDL: curvas simulado vs. exacto y convergencia
#   make demo        -> edificio de 10 pisos ante 4 sismos sintéticos
#   make bench       -> mide T(1) del producto de matrices y del simulador (unos minutos)
#   make bench-sim   -> solo el simulador (rápido)
#   make figuras     -> gráficos en results/figuras/ (Python + matplotlib)
#   make entregable  -> todo lo anterior en orden: lo que se presenta en S6
#   make clean       -> borra build/
#
# Semana 7 — memoria compartida (instrucciones en docs/GUIA_S7.md):
#   make omp         -> compila las versiones OpenMP (pruebas, mediciones y demo)
#   make test-omp    -> OpenMP idéntico al secuencial con 1, 2, 3, 4 y 8 hilos
#   make bench-omp   -> S(p) y E(p) del producto de matrices y del simulador
#   make demo-omp    -> la demo del edificio con el simulador OpenMP (4 hilos)
#   make go-test     -> pruebas de la versión Go (worker pool de goroutines)
#   make go-bench    -> S(p) y E(p) de la versión Go
#   make figuras-s7  -> gráficos de speedup y eficiencia en results/figuras/
#
# Linux / WSL: make ...      Windows (WinLibs, desde Git Bash): mingw32-make ...
#
# IMPORTANTE: todas las versiones (secuencial y paralelas) se compilan con
# las MISMAS banderas de optimización, o el speedup no es comparable.

CC      = gcc
CFLAGS  = -O2 -std=c11 -Wall -Wextra -D_POSIX_C_SOURCE=200809L
INC     = -Iinclude
LDLIBS  = -lm
BUILD   = build

ifeq ($(OS),Windows_NT)
  EXE = .exe
  PY ?= python
else
  EXE =
  PY ?= python3
endif

LIB_SRC = src/matrix.c src/generators.c src/seq.c src/verify.c src/timer.c \
          src/building.c src/ground_motion.c src/sim.c
HEADERS = $(wildcard include/*.h)

TEST_SEQ  = $(BUILD)/test_seq$(EXE)
TEST_SIM  = $(BUILD)/test_sim$(EXE)
BENCH_SEQ = $(BUILD)/bench_seq$(EXE)
BENCH_SIM = $(BUILD)/bench_sim$(EXE)
DEMO      = $(BUILD)/demo_sismo$(EXE)
VALIDAR   = $(BUILD)/validar_1gdl$(EXE)

# Semana 7: mismas CFLAGS + -fopenmp (el secuencial de referencia se compila
# dentro de los mismos programas, con las mismas banderas)
OMPFLAGS      = -fopenmp
OMP_SRC       = src/omp/matmul_omp.c src/omp/sim_omp.c
TEST_OMP      = $(BUILD)/test_omp$(EXE)
BENCH_OMP     = $(BUILD)/bench_omp$(EXE)
BENCH_SIM_OMP = $(BUILD)/bench_sim_omp$(EXE)
DEMO_OMP      = $(BUILD)/demo_sismo_omp$(EXE)
HILOS        ?= 1,2,4,8

.PHONY: all test validar demo bench bench-sim figuras entregable env clean \
        omp test-omp bench-omp demo-omp go-test go-bench figuras-s7

all: $(TEST_SEQ) $(TEST_SIM) $(BENCH_SEQ) $(BENCH_SIM) $(DEMO) $(VALIDAR)

$(BUILD):
	mkdir -p $(BUILD)

results:
	mkdir -p results

$(TEST_SEQ): tests/test_seq.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/test_seq.c $(LIB_SRC) -o $@ $(LDLIBS)

$(TEST_SIM): tests/test_sim.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/test_sim.c $(LIB_SRC) -o $@ $(LDLIBS)

$(BENCH_SEQ): bench/bench_seq.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) bench/bench_seq.c $(LIB_SRC) -o $@ $(LDLIBS)

$(BENCH_SIM): bench/bench_sim.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) bench/bench_sim.c $(LIB_SRC) -o $@ $(LDLIBS)

$(DEMO): apps/demo_sismo.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) apps/demo_sismo.c $(LIB_SRC) -o $@ $(LDLIBS)

$(VALIDAR): apps/validar_1gdl.c $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) apps/validar_1gdl.c $(LIB_SRC) -o $@ $(LDLIBS)

test: $(TEST_SEQ) $(TEST_SIM)
	./$(TEST_SEQ)
	./$(TEST_SIM)

validar: $(VALIDAR) | results
	./$(VALIDAR)

demo: $(DEMO) | results
	./$(DEMO) 10 4 | tee results/demo_salida.txt

bench: $(TEST_SEQ) $(TEST_SIM) $(BENCH_SEQ) $(BENCH_SIM) | results
	./$(TEST_SEQ) > /dev/null && ./$(TEST_SIM) > /dev/null || (echo "La verificación falla: no se mide nada." && exit 1)
	./$(BENCH_SEQ) 5 256 512 1024 2048 > results/t1_$$(hostname).csv
	@echo "CSV guardado en results/t1_$$(hostname).csv"
	./$(BENCH_SIM) 5 400 8 > results/t1_sim_$$(hostname).csv
	@echo "CSV guardado en results/t1_sim_$$(hostname).csv"

bench-sim: $(TEST_SIM) $(BENCH_SIM) | results
	./$(TEST_SIM) > /dev/null || (echo "La verificación falla: no se mide nada." && exit 1)
	./$(BENCH_SIM) 5 400 8 > results/t1_sim_$$(hostname).csv
	@echo "CSV guardado en results/t1_sim_$$(hostname).csv"

figuras: | results
	$(PY) scripts/graficos.py

entregable: test validar demo bench figuras
	@echo
	@echo "Listo: resultados en results/ y figuras en results/figuras/"

env: | results
	bash scripts/check_env.sh

# ---------------- Semana 7: OpenMP y Go ----------------

omp: $(TEST_OMP) $(BENCH_OMP) $(BENCH_SIM_OMP) $(DEMO_OMP)

$(TEST_OMP): tests/test_omp.c $(LIB_SRC) $(OMP_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) tests/test_omp.c $(LIB_SRC) $(OMP_SRC) -o $@ $(LDLIBS)

$(BENCH_OMP): bench/bench_omp.c $(LIB_SRC) $(OMP_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) bench/bench_omp.c $(LIB_SRC) $(OMP_SRC) -o $@ $(LDLIBS)

$(BENCH_SIM_OMP): bench/bench_sim_omp.c $(LIB_SRC) $(OMP_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) bench/bench_sim_omp.c $(LIB_SRC) $(OMP_SRC) -o $@ $(LDLIBS)

$(DEMO_OMP): apps/demo_sismo.c $(LIB_SRC) $(OMP_SRC) $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) apps/demo_sismo.c $(LIB_SRC) $(OMP_SRC) -o $@ $(LDLIBS)

test-omp: $(TEST_OMP)
	./$(TEST_OMP)

bench-omp: $(TEST_OMP) $(BENCH_OMP) $(BENCH_SIM_OMP) | results
	./$(TEST_OMP) > /dev/null || (echo "La verificación OpenMP falla: no se mide nada." && exit 1)
	./$(BENCH_OMP) 5 $(HILOS) 256 512 1024 2048 > results/omp_$$(hostname).csv
	@echo "CSV guardado en results/omp_$$(hostname).csv"
	./$(BENCH_SIM_OMP) 5 400 8 $(HILOS) > results/omp_sim_$$(hostname).csv
	@echo "CSV guardado en results/omp_sim_$$(hostname).csv"

demo-omp: $(DEMO_OMP) | results
	OMP_NUM_THREADS=4 ./$(DEMO_OMP) 10 4 | tee results/demo_omp_salida.txt

go-test:
	cd go && go test -v ./...

go-bench: | results
	cd go && go test ./... > /dev/null || (echo "La verificación Go falla: no se mide nada." && exit 1)
	cd go && go run . -reps 5 -hilos $(HILOS) -n 256,512,1024 > ../results/go_$$(hostname).csv
	@echo "CSV guardado en results/go_$$(hostname).csv"

figuras-s7: | results
	$(PY) scripts/graficos_s7.py

clean:
	rm -rf $(BUILD)
