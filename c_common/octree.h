#ifndef OCTREE_H
#define OCTREE_H

#include <stdint.h>

#include "morton.h"
#include "particulas.h"

/*
 * Octree en ARREGLOS PLANOS: cada nodo es un número entero (0 = raíz) y sus
 * datos están en la posición de ese número en cada arreglo. No hay punteros,
 * así que el mismo árbol se puede copiar a la GPU, compartir entre procesos
 * de Python o enviar por MPI sin traducirlo.
 *
 *   hijos[8*nodo + o]   número del hijo en el octante o (0..7), o -1 si está vacío
 *   inicio[nodo], fin[nodo]
 *                       partículas de la celda: las del tramo [inicio, fin) del
 *                       arreglo de partículas ORDENADO por Morton. Gracias al
 *                       orden Morton, toda celda es un tramo contiguo.
 *   masa[nodo]          masa total de la celda
 *   com[3*nodo + c]     centro de masa
 *   centro[3*nodo + c]  centro geométrico del cubo de la celda
 *   lado[nodo]          lado del cubo
 *
 * Una HOJA es un nodo sin hijos. Normalmente tiene 1 partícula; solo cuando se
 * llega a la profundidad máxima puede tener varias (partículas coincidentes o
 * casi), y en el recorrido se suman una por una.
 */
typedef struct {
    int num_nodos;
    int capacidad;
    int max_profundidad;
    int *hijos;
    int *inicio;
    int *fin;
    double *masa;
    double *com;
    double *centro;
    double *lado;
} Octree;

/* Tramos con a lo sumo esta cantidad de partículas se construyen como un
 * subárbol aparte (una task de OpenMP cada uno). */
#define UMBRAL_SUBARBOL 1024

/* Construye el árbol a partir de partículas YA ORDENADAS por clave Morton.
 * max_profundidad: entre 1 y MORTON_NIVELES (21). Devuelve 0 si todo salió bien.
 * Compilado con -fopenmp usa construir_octree_paralelo; sin -fopenmp, la
 * recursiva (la más rápida en un solo hilo, base honesta del speedup). */
int construir_octree(Octree *arbol, const Particulas *p, const uint64_t *claves, Caja caja, int max_profundidad);

/* Construcción recursiva, toda secuencial (nodos en preorden). */
int construir_octree_recursivo(Octree *arbol, const Particulas *p, const uint64_t *claves, Caja caja,
                               int max_profundidad);

/* Construcción en paralelo a partir del orden Morton, con omp task:
 *   1. arriba del árbol (secuencial): se parte hasta tramos de <= UMBRAL_SUBARBOL
 *   2. una task por tramo CUENTA los nodos de su subárbol
 *   3. suma de prefijos: cada subárbol recibe un rango de números propio
 *   4. una task por tramo CONSTRUYE su subárbol dentro de su rango
 *   5. masa y centro de masa de los nodos de arriba
 * La numeración depende solo del orden Morton, no de qué hilo terminó
 * primero: el árbol sale igual con cualquier número de hilos. Sin -fopenmp
 * las tasks corren una tras otra (así lo usan las pruebas secuenciales). */
int construir_octree_paralelo(Octree *arbol, const Particulas *p, const uint64_t *claves, Caja caja,
                              int max_profundidad);

static inline int es_hoja(const Octree *arbol, int nodo) {
    for (int o = 0; o < 8; o++) {
        if (arbol->hijos[8 * nodo + o] != -1) return 0;
    }
    return 1;
}

/* Profundidad del árbol (la raíz tiene profundidad 0). */
int profundidad_octree(const Octree *arbol);

void liberar_octree(Octree *arbol);

#endif
