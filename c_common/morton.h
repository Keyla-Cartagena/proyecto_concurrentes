#ifndef MORTON_H
#define MORTON_H

#include <stdint.h>

#include "particulas.h"

/*
 * Curva de Morton (orden Z) en 3D con 21 bits por eje.
 *
 * 1. Se calcula un CUBO que contiene todas las partículas (caja global).
 * 2. Cada coordenada se convierte en un entero de 21 bits: 0 .. 2^21 - 1.
 * 3. Se entrelazan los bits de x, y, z en un entero de 63 bits:
 *
 *        clave = x20 y20 z20  x19 y19 z19  ...  x0 y0 z0
 *
 * Los 3 bits más altos dicen en qué octante de la raíz está la partícula,
 * los 3 siguientes en qué sub-octante, y así hasta el nivel 21. Por eso, al
 * ordenar las partículas por clave, cada celda del octree queda como un
 * TRAMO CONTIGUO del arreglo. Esa propiedad es la que usan la construcción
 * paralela del árbol, el reparto de trabajo en MPI y los warps en CUDA.
 *
 * Número de octante (0..7) = bit_x * 4 + bit_y * 2 + bit_z.
 */

#define MORTON_BITS 21
#define MORTON_NIVELES MORTON_BITS
#define MORTON_MAX ((1u << MORTON_BITS) - 1u)

/* Cubo que contiene todas las partículas: esquina mínima y lado. */
typedef struct {
    double origen[3];
    double lado;
} Caja;

Caja calcular_caja(const double *pos, int n);

/* Separa los 21 bits de v dejando dos ceros entre cada uno:
 * ...b2 b1 b0  ->  ...b2 0 0 b1 0 0 b0 */
uint64_t expandir_bits(uint32_t v);

/* Clave de Morton de un punto dentro de la caja. */
uint64_t clave_morton(const double *punto, Caja caja);

/* Octante (0..7) de una clave en un nivel del árbol: nivel 0 = hijos de la raíz. */
static inline int octante_en_nivel(uint64_t clave, int nivel) {
    return (int)((clave >> (3 * (MORTON_NIVELES - 1 - nivel))) & 7u);
}

void calcular_claves(const double *pos, int n, Caja caja, uint64_t *claves);

/* Ordena las claves de menor a mayor con radix sort (8 pasadas de 8 bits)
 * y aplica la misma permutación a `indices`. Antes de llamar, indices[i] = i;
 * al terminar, indices[k] = posición original de la k-ésima partícula. */
int ordenar_por_clave(uint64_t *claves, int *indices, int n);

/* Reordena pos, vel y masa según `indices` (la salida de ordenar_por_clave). */
int permutar_particulas(Particulas *p, const int *indices);

#endif
