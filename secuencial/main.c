/*
 * Barnes-Hut secuencial en C: la base de las versiones OpenMP, MPI y CUDA.
 *
 * Estado actual: lee las partículas, calcula la caja global y las claves
 * Morton, y ordena las partículas por clave. El octree, el recorrido y el
 * integrador se agregan en los siguientes pasos.
 *
 * Uso:  ./bh_secuencial ARCHIVO [--theta T] [--eps E] [--dt D] [--pasos P] [--salida A]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "morton.h"
#include "parametros.h"
#include "particulas.h"
#include "tiempo.h"

int main(int argc, char **argv) {
    Parametros par;
    leer_parametros(argc, argv, &par);
    imprimir_parametros(&par);

    Particulas p;
    double t0 = segundos();
    if (leer_particulas(par.entrada, &p) != 0) return 1;
    double t_lectura = segundos() - t0;
    int n = p.n;

    uint64_t *claves = malloc(sizeof(uint64_t) * (size_t)n);
    /* orden[k] = índice ORIGINAL de la partícula que queda en la posición k.
     * Se necesita para escribir las aceleraciones en el orden del archivo
     * de entrada, que es el que espera el script de verificación. */
    int *orden = malloc(sizeof(int) * (size_t)n);
    if (!claves || !orden) {
        fprintf(stderr, "error: sin memoria\n");
        return 1;
    }

    /* ---- Fase: claves Morton y ordenamiento ---- */
    double t1 = segundos();
    Caja caja = calcular_caja(p.pos, n);
    calcular_claves(p.pos, n, caja, claves);
    for (int i = 0; i < n; i++) orden[i] = i;
    if (ordenar_por_clave(claves, orden, n) != 0) return 1;
    if (permutar_particulas(&p, orden) != 0) return 1;
    double t_orden = segundos() - t1;

    printf("N = %d\n", n);
    printf("caja: origen (%.4f, %.4f, %.4f), lado %.6f\n", caja.origen[0], caja.origen[1], caja.origen[2],
           caja.lado);
    printf("tiempo lectura: %.4f s\n", t_lectura);
    printf("tiempo claves Morton + ordenamiento: %.4f s\n", t_orden);

    free(claves);
    free(orden);
    liberar_particulas(&p);
    return 0;
}
