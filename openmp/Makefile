# Barnes-Hut con OpenMP. Se compila dentro de WSL Ubuntu:
#   make          compila bh_openmp
#   make test     corre las pruebas de C con 4 hilos
#   make clean    borra los binarios
#
# Usa EL MISMO código que la versión secuencial (main.c y c_common/), pero con
# -fopenmp: así se activan los #pragma omp de los ciclos.

CC      = gcc
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -fopenmp -I../c_common
LDLIBS  = -lm

COMUN   = ../c_common/particulas.c ../c_common/parametros.c ../c_common/morton.c ../c_common/octree.c \
          ../c_common/fuerzas.c ../c_common/simulacion.c

all: bh_openmp

bh_openmp: ../secuencial/main.c $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) ../secuencial/main.c $(COMUN) -o $@ $(LDLIBS)

test_%: ../tests/c/test_%.c $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) $< $(COMUN) -o $@ $(LDLIBS)

# Las pruebas son las mismas de la versión secuencial, ahora con 4 hilos
test: test_morton test_octree test_fuerzas test_simulacion
	OMP_NUM_THREADS=4 ./test_morton
	OMP_NUM_THREADS=4 ./test_octree
	OMP_NUM_THREADS=4 ./test_fuerzas
	OMP_NUM_THREADS=4 ./test_simulacion

clean:
	rm -f bh_openmp test_morton test_octree test_fuerzas test_simulacion

.PHONY: all test clean
