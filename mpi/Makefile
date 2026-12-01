# Barnes-Hut con MPI en C. Se compila dentro de WSL Ubuntu (Open MPI):
#   make          compila bh_mpi y las pruebas
#   make test     corre las pruebas con 1, 2, 3, 4 y 8 procesos
#   make clean    borra los binarios
# Con más procesos que núcleos, mpirun necesita --oversubscribe.

CC      = mpicc
# -Wno-unknown-pragmas: los #pragma omp de c_common se ignoran sin -fopenmp
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -Wno-unknown-pragmas -I../c_common -I.
LDLIBS  = -lm
MPIRUN  = mpirun --oversubscribe

COMUN   = ../c_common/particulas.c ../c_common/parametros.c ../c_common/morton.c ../c_common/octree.c \
          ../c_common/fuerzas.c ../c_common/simulacion.c
PROPIOS = particion.c let.c

all: bh_mpi test_particion test_let

bh_mpi: main.c $(PROPIOS) $(COMUN) ../c_common/*.h *.h
	$(CC) $(CFLAGS) main.c $(PROPIOS) $(COMUN) -o $@ $(LDLIBS)

test_%: ../tests/c/test_%.c $(PROPIOS) $(COMUN) ../c_common/*.h *.h
	$(CC) $(CFLAGS) $< $(PROPIOS) $(COMUN) -o $@ $(LDLIBS)

test: test_particion test_let
	for p in 1 2 3 4 8; do $(MPIRUN) -np $$p ./test_particion || exit 1; done
	for p in 1 2 3 4 8; do $(MPIRUN) -np $$p ./test_let || exit 1; done

clean:
	rm -f bh_mpi test_particion test_let

.PHONY: all test clean
