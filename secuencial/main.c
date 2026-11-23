/*
 * Barnes-Hut secuencial en C: la base de las versiones OpenMP, MPI y CUDA.
 *
 * Estado actual: lee las partículas, calcula la caja global y las claves
 * Morton, ordena las partículas por clave, construye el octree con masa y
 * centro de masa y calcula las aceleraciones recorriendo el árbol.
 * El integrador leapfrog se agrega en el siguiente paso.
 *
 * Uso:  ./bh_secuencial ARCHIVO [--theta T] [--eps E] [--dt D] [--pasos P] [--salida A]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "fuerzas.h"
#include "morton.h"
#include "octree.h"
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

    /* ---- Fase: construcción del octree (con masa y centro de masa) ---- */
    Octree arbol;
    double t2 = segundos();
    if (construir_octree(&arbol, &p, claves, caja, par.prof_max) != 0) return 1;
    double t_arbol = segundos() - t2;

    /* ---- Fase: recorrido del árbol (cálculo de aceleraciones) ---- */
    double *acc = malloc(sizeof(double) * 3 * (size_t)n);
    int *costo = malloc(sizeof(int) * (size_t)n);
    if (!acc || !costo) {
        fprintf(stderr, "error: sin memoria\n");
        return 1;
    }
    double t3 = segundos();
    calcular_aceleraciones(&arbol, &p, par.theta, par.eps, acc, costo);
    double t_recorrido = segundos() - t3;

    long total_interacciones = 0;
    int max_costo = 0;
    for (int k = 0; k < n; k++) {
        total_interacciones += costo[k];
        if (costo[k] > max_costo) max_costo = costo[k];
    }

    if (par.salida) {
        /* Devolver las aceleraciones al orden del archivo de entrada:
         * la partícula k (orden Morton) era la orden[k] del archivo. */
        double *acc_original = malloc(sizeof(double) * 3 * (size_t)n);
        if (!acc_original) return 1;
        for (int k = 0; k < n; k++) {
            for (int c = 0; c < 3; c++) acc_original[3 * orden[k] + c] = acc[3 * k + c];
        }
        if (escribir_aceleraciones(par.salida, acc_original, n) != 0) return 1;
        free(acc_original);
    }

    printf("N = %d\n", n);
    printf("caja: origen (%.4f, %.4f, %.4f), lado %.6f\n", caja.origen[0], caja.origen[1], caja.origen[2],
           caja.lado);
    printf("octree: %d nodos, profundidad %d, masa raíz %.15g\n", arbol.num_nodos, profundidad_octree(&arbol),
           arbol.masa[0]);
    printf("tiempo lectura: %.4f s\n", t_lectura);
    printf("tiempo claves Morton + ordenamiento: %.4f s\n", t_orden);
    printf("interacciones por partícula: promedio %.1f, máximo %d (suma directa: %d)\n",
           (double)total_interacciones / n, max_costo, n - 1);
    printf("tiempo construcción del octree: %.4f s\n", t_arbol);
    printf("tiempo recorrido (fuerzas): %.4f s\n", t_recorrido);
    if (par.salida) printf("aceleraciones -> %s\n", par.salida);

    free(acc);
    free(costo);
    liberar_octree(&arbol);
    free(claves);
    free(orden);
    liberar_particulas(&p);
    return 0;
}
