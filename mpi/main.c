/*
 * Barnes-Hut con MPI en C.
 *
 * 1. El proceso 0 lee las partículas y las reparte en bloques (MPI_Scatterv).
 * 2. Partición: caja global (MPI_Allreduce), claves Morton y separadores por
 *    costo; cada partícula viaja a su dueño (MPI_Alltoallv). Ver particion.c.
 * 3. Fuerzas: árbol local + Locally Essential Tree (MPI_Alltoallv de los
 *    cuerpos que cada proceso necesita de los demás). Ver let.c.
 * 4. Leapfrog KDK: cada proceso mueve solo sus partículas; en cada paso se
 *    vuelve a particionar con el costo medido en el paso anterior.
 * 5. Energía (opcional) y resultados: se juntan en el proceso 0 (MPI_Gatherv)
 *    y se escriben en el orden del archivo, igual que bh_secuencial.
 *
 * Uso:  mpirun -np P ./bh_mpi ARCHIVO [--theta T] [--eps E] [--dt D] [--pasos K]
 *                                     [--energia K] [--salida A] [--final A]
 *       (con P mayor que los núcleos: mpirun --oversubscribe)
 */

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "let.h"
#include "parametros.h"
#include "particion.h"
#include "particulas.h"
#include "simulacion.h"
#include "tiempo.h"

static int rango = 0, procesos = 1;

/* Reparte las partículas del proceso 0 en bloques contiguos (el primer
 * reparto; la partición por costo viene después). */
static int repartir_desde_raiz(const Particulas *todas, int n_total, Locales *l) {
    int *cuantos = malloc(sizeof(int) * (size_t)procesos);
    int *desp = malloc(sizeof(int) * (size_t)procesos);
    int *cuantos3 = malloc(sizeof(int) * (size_t)procesos);
    int *desp3 = malloc(sizeof(int) * (size_t)procesos);
    for (int q = 0; q < procesos; q++) {
        int ini = (int)((long)n_total * q / procesos), fin = (int)((long)n_total * (q + 1) / procesos);
        cuantos[q] = fin - ini;
        desp[q] = ini;
        cuantos3[q] = 3 * cuantos[q];
        desp3[q] = 3 * ini;
    }
    int n = cuantos[rango];
    int error = reservar_locales(l, n) != 0;
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (!error) {
        l->p.n = n;
        const double *pos = rango == 0 ? todas->pos : NULL;
        const double *vel = rango == 0 ? todas->vel : NULL;
        const double *masa = rango == 0 ? todas->masa : NULL;
        MPI_Scatterv(pos, cuantos3, desp3, MPI_DOUBLE, l->p.pos, 3 * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(vel, cuantos3, desp3, MPI_DOUBLE, l->p.vel, 3 * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(masa, cuantos, desp, MPI_DOUBLE, l->p.masa, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int k = 0; k < n; k++) {
            l->id[k] = desp[rango] + k; /* fila del archivo */
            l->costo[k] = 1;            /* sin medición previa, todas pesan igual */
        }
    }
    free(cuantos);
    free(desp);
    free(cuantos3);
    free(desp3);
    return error ? -1 : 0;
}

/* Junta en el proceso 0 un arreglo de `ancho` doubles por partícula, en el
 * orden del archivo (fila id). En los demás procesos `salida` se ignora. */
static void juntar_en_raiz(const double *local, const int *id, int n, int ancho, int n_total, double *salida) {
    int *cuantos = malloc(sizeof(int) * (size_t)procesos);
    int *desp = malloc(sizeof(int) * (size_t)procesos);
    int *cuantos_a = malloc(sizeof(int) * (size_t)procesos);
    int *desp_a = malloc(sizeof(int) * (size_t)procesos);
    MPI_Gather(&n, 1, MPI_INT, cuantos, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int *ids = NULL;
    double *datos = NULL;
    if (rango == 0) {
        int total = 0;
        for (int q = 0; q < procesos; q++) {
            desp[q] = total;
            cuantos_a[q] = ancho * cuantos[q];
            desp_a[q] = ancho * total;
            total += cuantos[q];
        }
        ids = malloc(sizeof(int) * (size_t)n_total);
        datos = malloc(sizeof(double) * (size_t)ancho * (size_t)n_total);
    }
    MPI_Gatherv(id, n, MPI_INT, ids, cuantos, desp, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local, ancho * n, MPI_DOUBLE, datos, cuantos_a, desp_a, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rango == 0) {
        for (int k = 0; k < n_total; k++)
            for (int c = 0; c < ancho; c++) salida[(size_t)ancho * ids[k] + c] = datos[(size_t)ancho * k + c];
    }
    free(ids);
    free(datos);
    free(cuantos);
    free(desp);
    free(cuantos_a);
    free(desp_a);
}

/* Todas las partículas en el proceso 0, en el orden del archivo (energía y --final) */
static void juntar_particulas(const Locales *l, int n_total, Particulas *todas) {
    juntar_en_raiz(l->p.pos, l->id, l->p.n, 3, n_total, todas->pos);
    juntar_en_raiz(l->p.vel, l->id, l->p.n, 3, n_total, todas->vel);
    juntar_en_raiz(l->p.masa, l->id, l->p.n, 1, n_total, todas->masa);
}

static void imprimir_energia(const Particulas *p, double eps, int paso, double t, double e0) {
    double k = energia_cinetica(p);
    double u = energia_potencial_directa(p, eps);
    double e = k + u;
    double error = (e0 == 0.0) ? 0.0 : (e - e0) / fabs(e0);
    printf("energia paso %5d  t %.5f  K %.10f  U %.10f  E %.12f  error relativo %+.3e\n", paso, t, k, u, e, error);
}

/* El mayor valor entre todos los procesos (el más lento marca el tiempo) */
static double maximo(double x) {
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return x;
}

static void imprimir_tiempos(const char *titulo, const TiemposMPI *t) {
    double par = maximo(t->particion), arb = maximo(t->arbol), let = maximo(t->let), fue = maximo(t->fuerzas),
           mov = maximo(t->mover);
    long recibidos = t->cuerpos_recibidos;
    MPI_Allreduce(MPI_IN_PLACE, &recibidos, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    /* El proceso más rápido en las fuerzas: si está lejos del máximo, hay desbalance */
    double fue_min = t->fuerzas;
    MPI_Allreduce(MPI_IN_PLACE, &fue_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    if (rango == 0) {
        printf("%s (máximo entre procesos):\n", titulo);
        printf("  partición %.4f s | árbol local %.4f s | LET %.4f s | fuerzas %.4f s | kick+drift %.4f s\n", par,
               arb, let, fue, mov);
        printf("  cuerpos remotos recibidos por proceso (promedio): %.0f\n", (double)recibidos / procesos);
        printf("  fuerzas en el proceso más rápido: %.4f s\n", fue_min);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &procesos);

    Parametros par;
    leer_parametros(argc, argv, &par);
    if (rango == 0) {
        imprimir_parametros(&par);
        printf("MPI: %d procesos\n", procesos);
    }

    /* ---- Lectura en el proceso 0 y primer reparto ---- */
    Particulas todas = {0};
    int n_total = 0, error = 0;
    double t0 = segundos();
    if (rango == 0) {
        error = leer_particulas(par.entrada, &todas) != 0;
        if (!error) n_total = todas.n;
    }
    MPI_Bcast(&error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (error) {
        MPI_Finalize();
        return 1;
    }
    MPI_Bcast(&n_total, 1, MPI_INT, 0, MPI_COMM_WORLD);
    double t_lectura = segundos() - t0;
    if (rango != 0) reservar_particulas(&todas, n_total); /* para energía y --final */

    Locales l;
    if (repartir_desde_raiz(&todas, n_total, &l) != 0) MPI_Abort(MPI_COMM_WORLD, 1);

    /* ---- Fuerzas iniciales ---- */
    Caja caja;
    TiemposMPI inicial = {0};
    double ta = segundos();
    if (particionar(&l, &caja, MPI_COMM_WORLD) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    inicial.particion = segundos() - ta;
    double *acc = malloc(sizeof(double) * 3 * (size_t)(n_total > 0 ? n_total : 1));
    if (fuerzas_let(&l, caja, par.theta, par.eps, par.prof_max, acc, &inicial, MPI_COMM_WORLD) != 0)
        MPI_Abort(MPI_COMM_WORLD, 1);

    long interacciones = 0;
    int max_costo = 0;
    for (int k = 0; k < l.p.n; k++) {
        interacciones += l.costo[k];
        if (l.costo[k] > max_costo) max_costo = l.costo[k];
    }
    MPI_Allreduce(MPI_IN_PLACE, &interacciones, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &max_costo, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    int n_min = l.p.n, n_max = l.p.n;
    MPI_Allreduce(MPI_IN_PLACE, &n_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &n_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (rango == 0) {
        printf("N = %d\n", n_total);
        printf("partículas por proceso: mínimo %d, máximo %d\n", n_min, n_max);
        printf("interacciones por partícula: promedio %.1f, máximo %d (suma directa: %d)\n",
               (double)interacciones / n_total, max_costo, n_total - 1);
        printf("tiempo lectura: %.4f s\n", t_lectura);
    }
    imprimir_tiempos("fuerzas iniciales", &inicial);

    if (par.salida) {
        double *acc_original = rango == 0 ? malloc(sizeof(double) * 3 * (size_t)n_total) : NULL;
        juntar_en_raiz(acc, l.id, l.p.n, 3, n_total, acc_original);
        if (rango == 0) {
            if (escribir_aceleraciones(par.salida, acc_original, n_total) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
            printf("aceleraciones -> %s\n", par.salida);
        }
        free(acc_original);
    }

    /* ---- Integración en el tiempo (leapfrog KDK) ---- */
    if (par.pasos > 0) {
        double e0 = 0.0;
        if (par.energia > 0) {
            juntar_particulas(&l, n_total, &todas);
            if (rango == 0) {
                e0 = energia_cinetica(&todas) + energia_potencial_directa(&todas, par.eps);
                imprimir_energia(&todas, par.eps, 0, 0.0, e0);
            }
        }

        TiemposMPI pasos = {0};
        MPI_Barrier(MPI_COMM_WORLD);
        double t_inicio = segundos();
        for (int s = 1; s <= par.pasos; s++) {
            /* kick + drift con las fuerzas actuales: solo mis partículas */
            double tm = segundos();
            kick(&l.p, acc, 0.5 * par.dt);
            drift(&l.p, par.dt);
            pasos.mover += segundos() - tm;

            /* Las partículas se movieron: nueva partición con el costo del
             * paso anterior y fuerzas nuevas (acc queda en el nuevo orden) */
            double tp = segundos();
            if (particionar(&l, &caja, MPI_COMM_WORLD) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
            pasos.particion += segundos() - tp;
            if (fuerzas_let(&l, caja, par.theta, par.eps, par.prof_max, acc, &pasos, MPI_COMM_WORLD) != 0)
                MPI_Abort(MPI_COMM_WORLD, 1);

            tm = segundos();
            kick(&l.p, acc, 0.5 * par.dt);
            pasos.mover += segundos() - tm;

            /* la energía no cuenta en el tiempo de simulación */
            if (par.energia > 0 && (s % par.energia == 0 || s == par.pasos)) {
                double pausa = segundos();
                juntar_particulas(&l, n_total, &todas);
                if (rango == 0) imprimir_energia(&todas, par.eps, s, s * par.dt, e0);
                MPI_Barrier(MPI_COMM_WORLD);
                t_inicio += segundos() - pausa;
            }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t_total = segundos() - t_inicio;
        if (rango == 0) {
            printf("pasos: %d  (dt %g, tiempo simulado %g)\n", par.pasos, par.dt, par.pasos * par.dt);
            printf("tiempo total de los pasos: %.4f s  (%.4f s por paso)\n", t_total, t_total / par.pasos);
        }
        imprimir_tiempos("pasos", &pasos);
    }

    if (par.final) {
        juntar_particulas(&l, n_total, &todas);
        if (rango == 0) {
            if (escribir_particulas(par.final, &todas, NULL) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
            printf("estado final -> %s\n", par.final);
        }
    }

    free(acc);
    liberar_locales(&l);
    liberar_particulas(&todas);
    MPI_Finalize();
    return 0;
}
