# Barnes-Hut secuencial en C. Se compila dentro de WSL Ubuntu:
#   make          compila bh_secuencial
#   make test     compila y corre las pruebas de C
#   make clean    borra los binarios

CC      = gcc
# -Wno-unknown-pragmas: los #pragma omp de c_common se ignoran sin -fopenmp
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -Wno-unknown-pragmas -I../c_common
LDLIBS  = -lm

COMUN   = ../c_common/particulas.c ../c_common/parametros.c ../c_common/morton.c ../c_common/octree.c \
          ../c_common/fuerzas.c ../c_common/simulacion.c

all: bh_secuencial

bh_secuencial: main.c $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) main.c $(COMUN) -o $@ $(LDLIBS)

test_%: ../tests/c/test_%.c $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) $< $(COMUN) -o $@ $(LDLIBS)

test: test_morton test_octree test_fuerzas test_simulacion
	./test_morton
	./test_octree
	./test_fuerzas
	./test_simulacion

clean:
	rm -f bh_secuencial test_morton test_octree test_fuerzas test_simulacion

.PHONY: all test clean
