#include "fuerzas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Suma a `acc` la atracción de una masa m situada en (x, y, z) sobre el punto r:
 *   acc += m * d / (|d|^2 + eps^2)^(3/2),   d = (x, y, z) - r            */
static inline void sumar_atraccion(const double r[3], double x, double y, double z, double m, double eps2,
                                   double acc[3]) {
    double dx = x - r[0], dy = y - r[1], dz = z - r[2];
    double dist2 = dx * dx + dy * dy + dz * dz + eps2;
    double inv = 1.0 / sqrt(dist2);
    double f = m * inv * inv * inv;
    acc[0] += f * dx;
    acc[1] += f * dy;
    acc[2] += f * dz;
}

int aceleracion_particula(const Octree *a, const Particulas *p, int i, double theta, double eps, double acc[3]) {
    const double *r = &p->pos[3 * i];
    double eps2 = eps * eps;
    double theta2 = theta * theta;
    int interacciones = 0;
    acc[0] = acc[1] = acc[2] = 0.0;

    int pila[PILA_MAX];
    int tope = 0;
    pila[tope++] = 0; /* empezar en la raíz */

    while (tope > 0) {
        int nodo = pila[--tope];
        int ini = a->inicio[nodo], fin = a->fin[nodo];

        if (es_hoja(a, nodo)) {
            /* Hoja: interacción exacta con cada partícula (sin contar a i) */
            for (int j = ini; j < fin; j++) {
                if (j == i) continue;
                sumar_atraccion(r, p->pos[3 * j], p->pos[3 * j + 1], p->pos[3 * j + 2], p->masa[j], eps2, acc);
                interacciones++;
            }
            continue;
        }

        int contiene_a_i = (ini <= i && i < fin);
        if (!contiene_a_i) {
            /* Criterio de apertura: lado / d < theta   <=>   lado^2 < theta^2 * d^2
             * (se compara al cuadrado para no calcular una raíz) */
            const double *com = &a->com[3 * nodo];
            double dx = com[0] - r[0], dy = com[1] - r[1], dz = com[2] - r[2];
            double d2 = dx * dx + dy * dy + dz * dz;
            double s = a->lado[nodo];
            if (s * s < theta2 * d2) {
                sumar_atraccion(r, com[0], com[1], com[2], a->masa[nodo], eps2, acc);
                interacciones++;
                continue;
            }
        }

        /* Abrir la celda: apilar sus hijos */
        for (int o = 0; o < 8; o++) {
            int h = a->hijos[8 * nodo + o];
            if (h == -1) continue;
            if (tope == PILA_MAX) {
                fprintf(stderr, "error: la pila del recorrido se llenó (PILA_MAX = %d)\n", PILA_MAX);
                exit(1);
            }
            pila[tope++] = h;
        }
    }
    return interacciones;
}

void calcular_aceleraciones(const Octree *a, const Particulas *p, double theta, double eps, double *acc, int *costo) {
    /* OpenMP: cada partícula es independiente (lee el árbol, que no cambia, y
     * escribe solo acc[3i..3i+2] y costo[i]), así que no hay carreras.
     * schedule(runtime): el reparto se elige al ejecutar con --schedule y
     * --chunk (omp_set_schedule en main). Por defecto es dynamic con chunk 64:
     * las partículas de zonas densas cuestan hasta 3 veces más, y con static
     * unos hilos terminarían mucho antes que otros.
     * Sin -fopenmp el pragma se ignora y el ciclo es secuencial. */
#pragma omp parallel for schedule(runtime)
    for (int i = 0; i < p->n; i++) {
        int c = aceleracion_particula(a, p, i, theta, eps, &acc[3 * i]);
        if (costo) costo[i] = c;
    }
}
