#ifndef FUERZAS_H
#define FUERZAS_H

#include "octree.h"
#include "particulas.h"

/*
 * Cálculo de aceleraciones recorriendo el octree (Barnes-Hut).
 *
 * Para la partícula i se recorre el árbol desde la raíz con una PILA
 * EXPLÍCITA (sin recursión, igual que en CUDA). Para cada nodo sacado de la pila:
 *
 *   - si es una hoja: se suma cada partícula j de la hoja (j != i) exactamente;
 *   - si la celda CONTIENE a i: se abre siempre (si no, i se atraería a sí misma
 *     a través del centro de masa de su propia celda);
 *   - si lado / distancia < theta: la celda está lejos y se trata como UNA
 *     partícula con su masa total en su centro de masa;
 *   - si no: se abre y se apilan sus hijos.
 *
 * Con theta = 0 la condición nunca se cumple, se abren todas las celdas y el
 * resultado es la suma directa.
 *
 * Como las partículas están en orden Morton, "la celda contiene a i" es
 * simplemente inicio <= i < fin.
 */

/* Tamaño de la pila: en cada nivel se apilan como mucho 8 hijos y se saca 1,
 * así que alcanza con 8 * (21 + 1) = 176 entradas; se deja margen. */
#define PILA_MAX 256

/* Aceleración de la partícula i (en orden Morton). Devuelve cuántas
 * interacciones (celdas o partículas sumadas) hizo: es su COSTO, que se usa
 * para repartir el trabajo entre procesos e hilos. */
int aceleracion_particula(const Octree *arbol, const Particulas *p, int i, double theta, double eps, double acc[3]);

/* Aceleraciones de todas las partículas. acc tiene 3*N doubles.
 * costo (puede ser NULL) recibe las interacciones de cada partícula. */
void calcular_aceleraciones(const Octree *arbol, const Particulas *p, double theta, double eps, double *acc,
                            int *costo);

#endif
