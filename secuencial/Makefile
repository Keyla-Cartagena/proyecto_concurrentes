# Barnes-Hut secuencial en C. Se compila dentro de WSL Ubuntu:
#   make          compila bh_secuencial
#   make test     compila y corre las pruebas de C
#   make clean    borra los binarios

CC      = gcc
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -I../c_common
LDLIBS  = -lm

COMUN   = ../c_common/particulas.c ../c_common/parametros.c ../c_common/morton.c
PRUEBAS = ../tests/c/test_morton.c

all: bh_secuencial

bh_secuencial: main.c $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) main.c $(COMUN) -o $@ $(LDLIBS)

test_morton: $(PRUEBAS) $(COMUN) ../c_common/*.h
	$(CC) $(CFLAGS) $(PRUEBAS) $(COMUN) -o $@ $(LDLIBS)

test: test_morton
	./test_morton

clean:
	rm -f bh_secuencial test_morton

.PHONY: all test clean
