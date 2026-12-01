#ifndef PARTICION_H
#define PARTICION_H

#include <mpi.h>
#include <stdint.h>

#include "morton.h"
#include "particulas.h"

/*
 * Partición del dominio entre procesos MPI siguiendo la curva de Morton,
 * ponderada por el COSTO de cada partícula (sus interacciones en el paso
 * anterior).
 *
 * Idea: con todas las partículas ordenadas por clave Morton, el proceso r se
 * queda con un TRAMO CONTIGUO de la curva [separador[r-1], separador[r]).
 * Como un tramo contiguo de la curva es una región compacta del espacio,
 * cada proceso recibe partículas vecinas entre sí, y su árbol local cubre
 * pocas celdas (eso abarata el Locally Essential Tree).
 *
 * Los separadores se eligen para que cada proceso tenga ~1/P del costo TOTAL,
 * no 1/P de las partículas: en una zona densa cada partícula cuesta más, así
 * que esos procesos reciben menos partículas.
 *
 * Ningún proceso necesita ver todas las claves: los separadores se buscan por
 * BISECCIÓN sobre el valor de la clave (63 bits -> 63 rondas). En cada ronda
 * cada proceso cuenta, con su arreglo ordenado, cuánto costo local queda por
 * debajo de cada candidato, y un MPI_Allreduce suma esos P-1 números.
 */

/* Partículas que tiene un proceso, con lo que viaja junto a cada una. */
typedef struct {
    Particulas p;     /* pos, vel, masa (p.n = cuántas tiene este proceso) */
    int *id;          /* fila de la partícula en el archivo original */
    int *costo;       /* interacciones en el último cálculo de fuerzas (peso) */
    uint64_t *clave;  /* clave Morton con la caja GLOBAL */
    int capacidad;
} Locales;

int reservar_locales(Locales *l, int capacidad);
void liberar_locales(Locales *l);

/* Caja global: cada proceso calcula el mínimo y máximo de sus partículas y
 * MPI_Allreduce (MIN y MAX) los combina. Da exactamente la misma caja que
 * calcular_caja sobre todas las partículas juntas. */
Caja caja_global(const double *pos, int n, MPI_Comm comm);

/* Calcula las claves con la caja global y ordena las partículas locales por
 * clave (radix sort de c_common). */
int ordenar_locales(Locales *l, Caja caja);

/* Ordena por las claves que ya tienen (sin recalcularlas). */
int ordenar_por_claves_actuales(Locales *l);

/*
 * Separadores de la partición ponderada. Requiere las claves locales
 * ORDENADAS. Al terminar, separador[0..P-2] queda igual en todos los procesos
 * y el proceso r es dueño de las claves k con
 *     separador[r-1] <= k < separador[r]   (separador[-1] = 0, separador[P-1] = 2^63).
 * El separador r es la clave más pequeña s tal que el costo global de las
 * claves menores que s llega a r/P del costo total.
 */
void calcular_separadores(const uint64_t *clave, const int *costo, int n, uint64_t *separador, MPI_Comm comm);

/* Envía cada partícula a su dueño con MPI_Alltoallv (las locales están
 * ordenadas, así que lo que va a cada proceso es un tramo contiguo) y deja
 * las recibidas ordenadas por clave. Devuelve 0 si todo salió bien. */
int redistribuir(Locales *l, const uint64_t *separador, MPI_Comm comm);

/* Todo en orden: caja global, claves y orden local, separadores y
 * redistribución. Devuelve la caja global en *caja (la usa el árbol). */
int particionar(Locales *l, Caja *caja, MPI_Comm comm);

#endif
