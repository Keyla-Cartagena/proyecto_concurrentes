#ifndef SIMULACION_H
#define SIMULACION_H

#include "octree.h"
#include "particulas.h"

/*
 * Un paso de la simulación con leapfrog KDK (kick - drift - kick):
 *
 *   v += a(x) * dt/2        kick:  medio impulso con las fuerzas actuales
 *   x += v * dt             drift: las partículas se mueven un paso completo
 *   a  = fuerzas(x)         se reordena por Morton, se reconstruye el árbol
 *                           y se recorre (las partículas ya se movieron)
 *   v += a(x) * dt/2        kick:  el otro medio impulso con las fuerzas nuevas
 *
 * Leapfrog es simétrico en el tiempo (simpléctico): el error de energía queda
 * acotado y oscila en vez de crecer sin control, como pasa con Euler.
 * Cuesta UNA evaluación de fuerzas por paso, porque las fuerzas del final de
 * un paso son las del principio del siguiente.
 */

/* Tiempo acumulado en cada fase, para el desglose de rendimiento. */
typedef struct {
    double orden;   /* caja + claves Morton + ordenamiento + permutación */
    double arbol;   /* construcción del octree */
    double fuerzas; /* recorrido del árbol */
    double mover;   /* kicks y drift */
} TiemposFase;

/*
 * Reordena las partículas por Morton, reconstruye el árbol y calcula las
 * aceleraciones (en el NUEVO orden). `orden[k]` se actualiza para que siga
 * siendo el índice ORIGINAL (del archivo) de la partícula en la posición k.
 * `costo` puede ser NULL. `arbol` debe venir en ceros o con un árbol anterior,
 * que se libera. Devuelve 0 si todo salió bien.
 */
int calcular_fuerzas(Particulas *p, int *orden, Octree *arbol, double *acc, int *costo, double theta, double eps,
                     int prof_max, TiemposFase *t);

/* v += acc * h */
void kick(Particulas *p, const double *acc, double h);

/* x += v * h */
void drift(Particulas *p, double h);

/* Un paso completo KDK. `acc` debe traer las aceleraciones de las posiciones
 * actuales (las deja con las de las posiciones nuevas). */
int paso_leapfrog(Particulas *p, int *orden, Octree *arbol, double *acc, int *costo, double theta, double eps,
                  int prof_max, double dt, TiemposFase *t);

/* K = 1/2 sum m_i |v_i|^2 */
double energia_cinetica(const Particulas *p);

/* U = - sum_{i<j} m_i m_j / sqrt(|r_i - r_j|^2 + eps^2), EXACTA, O(N^2).
 * Usa el mismo eps que la fuerza: si no, la energía no se conserva. */
double energia_potencial_directa(const Particulas *p, double eps);

#endif
