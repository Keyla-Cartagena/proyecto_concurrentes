# Barnes-Hut en CUDA. Se compila en Colab (T4) o en un equipo con nvcc:
#   make                 compila bh_cuda para la GPU de este equipo
#   make ARQ=-arch=sm_75 compila para la T4 de Colab
#   make clean
# Los archivos de c_common (lectura, parámetros, energía) se compilan como C.

NVCC   = nvcc
ARQ   ?= -arch=native
FLAGS  = -O2 -std=c++17 $(ARQ) -I../c_common
COMUN  = ../c_common/particulas.c ../c_common/parametros.c ../c_common/morton.c ../c_common/octree.c \
         ../c_common/fuerzas.c ../c_common/simulacion.c

all: bh_cuda

bh_cuda: bh_cuda.cu $(COMUN) ../c_common/*.h
	$(NVCC) $(FLAGS) bh_cuda.cu $(COMUN) -o $@ -lm

clean:
	rm -f bh_cuda

.PHONY: all clean
