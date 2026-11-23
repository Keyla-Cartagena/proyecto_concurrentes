/*
 * Barnes-Hut secuencial en C: la base de las versiones OpenMP, MPI y CUDA.
 *
 * 1. Lee las partículas.
 * 2. Calcula las fuerzas iniciales: caja, claves Morton, ordenamiento,
 *    octree con masa y centro de masa, y recorrido del árbol.
 * 3. Avanza `--pasos` pasos con leapfrog KDK; en cada paso se reordena,
 *    se reconstruye el árbol y se recalculan las fuerzas.
 * 4. Opcional: mide la energía cada `--energia` pasos y escribe el estado final.
 *
 * Uso:  ./bh_secuencial ARCHIVO [--theta T] [--eps E] [--dt D] [--pasos P]
 *                               [--energia K] [--salida A] [--final A]
 *
 * VERSIÓN OPENMP: este mismo archivo, compilado con -fopenmp desde openmp/,
 * es bh_openmp. Los ciclos de c_common/ tienen `#pragma omp`, que gcc ignora
 * sin -fopenmp y activa con -fopenmp; _OPENMP solo existe en ese caso.
 * Así la física y el árbol están escritos UNA sola vez.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "fuerzas.h"
#include "octree.h"
#include "parametros.h"
#include "particulas.h"
#include "simulacion.h"
#include "tiempo.h"

static void imprimir_energia(const Particulas *p, double eps, int paso, double t, double e0) {
    double k = energia_cinetica(p);
    double u = energia_potencial_directa(p, eps);
    double e = k + u;
    double error = (e0 == 0.0) ? 0.0 : (e - e0) / fabs(e0);
    printf("energia paso %5d  t %.5f  K %.10f  U %.10f  E %.12f  error relativo %+.3e\n", paso, t, k, u, e, error);
}

#ifdef _OPENMP
/* Número de hilos y reparto de las fuerzas: el pragma de calcular_aceleraciones
 * usa schedule(runtime), que toma lo que se fije aquí. */
static void configurar_openmp(const Parametros *par) {
    omp_set_num_threads(par->hilos);
    omp_sched_t tipo = omp_sched_dynamic;
    if (strcmp(par->schedule, "static") == 0) tipo = omp_sched_static;
    if (strcmp(par->schedule, "guided") == 0) tipo = omp_sched_guided;
    omp_set_schedule(tipo, par->chunk);
    printf("OpenMP: %d hilos, fuerzas con schedule(%s, %d)\n", omp_get_max_threads(), par->schedule, par->chunk);
}
#endif

int main(int argc, char **argv) {
    Parametros par;
    leer_parametros(argc, argv, &par);
    imprimir_parametros(&par);
#ifdef _OPENMP
    configurar_openmp(&par);
#endif

    Particulas p;
    double t0 = segundos();
    if (leer_particulas(par.entrada, &p) != 0) return 1;
    double t_lectura = segundos() - t0;
    int n = p.n;

    /* orden[k] = índice ORIGINAL (fila del archivo) de la partícula que está
     * en la posición k. Las partículas se reordenan por Morton en cada paso;
     * con `orden` se escriben los resultados en el orden del archivo, que es
     * el que espera el script de verificación. */
    int *orden = malloc(sizeof(int) * (size_t)n);
    double *acc = malloc(sizeof(double) * 3 * (size_t)n);
    int *costo = malloc(sizeof(int) * (size_t)n);
    if (!orden || !acc || !costo) {
        fprintf(stderr, "error: sin memoria\n");
        return 1;
    }
    for (int k = 0; k < n; k++) orden[k] = k;

    /* ---- Fuerzas iniciales ---- */
    Octree arbol = {0};
    TiemposFase inicial = {0};
    if (calcular_fuerzas(&p, orden, &arbol, acc, costo, par.theta, par.eps, par.prof_max, &inicial) != 0) return 1;

    long total_interacciones = 0;
    int max_costo = 0;
    for (int k = 0; k < n; k++) {
        total_interacciones += costo[k];
        if (costo[k] > max_costo) max_costo = costo[k];
    }

    printf("N = %d\n", n);
    printf("octree: %d nodos, profundidad %d, masa raíz %.15g\n", arbol.num_nodos, profundidad_octree(&arbol),
           arbol.masa[0]);
    printf("interacciones por partícula: promedio %.1f, máximo %d (suma directa: %d)\n",
           (double)total_interacciones / n, max_costo, n - 1);
    printf("tiempo lectura: %.4f s\n", t_lectura);
    printf("tiempo claves Morton + ordenamiento: %.4f s\n", inicial.orden);
    printf("tiempo construcción del octree: %.4f s\n", inicial.arbol);
    printf("tiempo recorrido (fuerzas): %.4f s\n", inicial.fuerzas);

    if (par.salida) {
        /* La partícula k (orden Morton) era la orden[k] del archivo. */
        double *acc_original = malloc(sizeof(double) * 3 * (size_t)n);
        if (!acc_original) return 1;
        for (int k = 0; k < n; k++) {
            for (int c = 0; c < 3; c++) acc_original[3 * orden[k] + c] = acc[3 * k + c];
        }
        if (escribir_aceleraciones(par.salida, acc_original, n) != 0) return 1;
        free(acc_original);
        printf("aceleraciones -> %s\n", par.salida);
    }

    /* ---- Integración en el tiempo ---- */
    if (par.pasos > 0) {
        double e0 = 0.0;
        if (par.energia > 0) {
            e0 = energia_cinetica(&p) + energia_potencial_directa(&p, par.eps);
            imprimir_energia(&p, par.eps, 0, 0.0, e0);
        }

        TiemposFase pasos = {0};
        double t_inicio = segundos();
        for (int s = 1; s <= par.pasos; s++) {
            if (paso_leapfrog(&p, orden, &arbol, acc, NULL, par.theta, par.eps, par.prof_max, par.dt, &pasos) != 0)
                return 1;
            /* la energía no cuenta en el tiempo de simulación */
            if (par.energia > 0 && (s % par.energia == 0 || s == par.pasos)) {
                double pausa = segundos();
                imprimir_energia(&p, par.eps, s, s * par.dt, e0);
                t_inicio += segundos() - pausa;
            }
        }
        double t_total = segundos() - t_inicio;

        printf("pasos: %d  (dt %g, tiempo simulado %g)\n", par.pasos, par.dt, par.pasos * par.dt);
        printf("tiempo total de los pasos: %.4f s  (%.4f s por paso)\n", t_total, t_total / par.pasos);
        printf("  orden Morton %.4f s | árbol %.4f s | fuerzas %.4f s | kick+drift %.4f s\n", pasos.orden,
               pasos.arbol, pasos.fuerzas, pasos.mover);
    }

    if (par.final) {
        if (escribir_particulas(par.final, &p, orden) != 0) return 1;
        printf("estado final -> %s\n", par.final);
    }

    free(acc);
    free(costo);
    free(orden);
    liberar_octree(&arbol);
    liberar_particulas(&p);
    return 0;
}
