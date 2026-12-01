/*
 * Pruebas de la partición Morton ponderada (mpi/particion.c).
 * Correr con varios procesos desde mpi/:  make test
 *
 * Cada proceso genera las MISMAS N partículas pseudoaleatorias (misma semilla)
 * y se queda con una parte. Se prueba con dos repartos iniciales distintos
 * (bloques contiguos y por turnos): la partición final debe ser la misma,
 * porque solo depende de las claves y los costos, no de dónde empezó cada
 * partícula.
 */

#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "particion.h"

static int fallas = 0;
static int pruebas = 0;
static int rango = 0;

#define VERIFICAR(cond)                                                                    \
    do {                                                                                   \
        pruebas++;                                                                         \
        if (!(cond)) {                                                                     \
            fallas++;                                                                      \
            fprintf(stderr, "FALLA (proceso %d) %s:%d: %s\n", rango, __FILE__, __LINE__, #cond); \
        }                                                                                  \
    } while (0)

#define N_TOTAL 20000

/* Generador lineal congruente: el mismo en todos los procesos */
static double aleatorio(uint64_t *estado) {
    *estado = *estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(*estado >> 11) / (double)(1ULL << 53);
}

/* Partícula i: la mitad en un cubo pequeño (zona densa, costo alto) y la
 * otra mitad repartida en el cubo unitario. */
static void particula(int i, double pos[3], int *costo) {
    uint64_t estado = 12345u + (uint64_t)i * 7919u;
    int densa = i % 2 == 0;
    for (int c = 0; c < 3; c++) {
        double u = aleatorio(&estado);
        pos[c] = densa ? 0.3 + 0.01 * u : u;
    }
    *costo = densa ? 50 + i % 7 : 10 + i % 3;
}

/* Llena l con las partículas que le tocan a este proceso:
 * por_turnos = 0 -> bloques contiguos; 1 -> i % P == rango. */
static void repartir_inicial(Locales *l, int por_turnos, int procesos) {
    reservar_locales(l, N_TOTAL);
    int n = 0;
    for (int i = 0; i < N_TOTAL; i++) {
        int dueno = por_turnos ? i % procesos : (int)((int64_t)i * procesos / N_TOTAL);
        if (dueno != rango) continue;
        particula(i, &l->p.pos[3 * n], &l->costo[n]);
        for (int c = 0; c < 3; c++) l->p.vel[3 * n + c] = 0.0;
        l->p.masa[n] = 1.0 / N_TOTAL;
        l->id[n] = i;
        n++;
    }
    l->p.n = n;
}

/* Resumen de lo que quedó en este proceso: cuántas, suma de ids, costo */
typedef struct {
    int n;
    int64_t suma_id;
    int64_t costo;
} Resumen;

static Resumen resumir(const Locales *l) {
    Resumen r = {l->p.n, 0, 0};
    for (int k = 0; k < l->p.n; k++) {
        r.suma_id += l->id[k];
        r.costo += l->costo[k];
    }
    return r;
}

static void prueba_particion(int procesos, Resumen *resultado) {
    Locales l;
    repartir_inicial(&l, 0, procesos);
    Caja caja;
    VERIFICAR(particionar(&l, &caja, MPI_COMM_WORLD) == 0);

    /* 1. No se pierde ni se duplica ninguna partícula */
    Resumen r = resumir(&l);
    int64_t n_total = r.n, suma_total = r.suma_id, costo_total = r.costo, costo_max = r.costo;
    MPI_Allreduce(MPI_IN_PLACE, &n_total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &suma_total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &costo_total, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &costo_max, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
    VERIFICAR(n_total == N_TOTAL);
    VERIFICAR(suma_total == (int64_t)N_TOTAL * (N_TOTAL - 1) / 2);

    /* 2. Las claves locales quedan ordenadas y son las de la caja global */
    int ordenadas = 1, claves_ok = 1;
    for (int k = 0; k < l.p.n; k++) {
        if (k > 0 && l.clave[k - 1] > l.clave[k]) ordenadas = 0;
        if (l.clave[k] != clave_morton(&l.p.pos[3 * k], caja)) claves_ok = 0;
    }
    VERIFICAR(ordenadas);
    VERIFICAR(claves_ok);

    /* 3. Los tramos no se cruzan: la mayor clave del proceso r es menor que
     *    la menor del proceso r+1 (cada uno tiene un tramo de la curva). */
    uint64_t extremos[2] = {l.p.n ? l.clave[0] : UINT64_MAX, l.p.n ? l.clave[l.p.n - 1] : 0};
    uint64_t *todos = malloc(sizeof(uint64_t) * 2 * (size_t)procesos);
    MPI_Allgather(extremos, 2, MPI_UINT64_T, todos, 2, MPI_UINT64_T, MPI_COMM_WORLD);
    uint64_t ultimo = 0;
    int separados = 1;
    for (int q = 0; q < procesos; q++) {
        if (todos[2 * q] == UINT64_MAX) continue; /* proceso vacío */
        if (q > 0 && todos[2 * q] <= ultimo && ultimo != 0) separados = 0;
        ultimo = todos[2 * q + 1];
    }
    VERIFICAR(separados);
    free(todos);

    /* 4. Balance por COSTO: cada proceso tiene a lo sumo 1/P del total más
     *    lo que cuesta una partícula (el separador no parte una partícula). */
    VERIFICAR(r.costo * procesos <= costo_total + (int64_t)procesos * 56);
    VERIFICAR(costo_max * procesos <= costo_total + (int64_t)procesos * 56);
    if (rango == 0 && procesos > 1) {
        printf("  P=%d: costo por proceso máx %lld, ideal %.0f (+%.2f %%)\n", procesos, (long long)costo_max,
               (double)costo_total / procesos, 100.0 * ((double)costo_max * procesos / costo_total - 1.0));
    }

    /* 5. La zona densa cuesta más por partícula: con P > 1 los procesos que
     *    la tienen reciben MENOS partículas que los demás. */
    int64_t n_min = r.n, n_max = r.n;
    MPI_Allreduce(MPI_IN_PLACE, &n_min, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &n_max, 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
    if (procesos > 1) VERIFICAR(n_max > n_min);

    *resultado = r;
    liberar_locales(&l);
}

/* La misma partición sale si se empieza con otro reparto */
static void prueba_independiente_del_inicio(int procesos, Resumen antes) {
    Locales l;
    repartir_inicial(&l, 1, procesos);
    Caja caja;
    VERIFICAR(particionar(&l, &caja, MPI_COMM_WORLD) == 0);
    Resumen r = resumir(&l);
    VERIFICAR(r.n == antes.n);
    VERIFICAR(r.suma_id == antes.suma_id);
    VERIFICAR(r.costo == antes.costo);

    /* Y particionar de nuevo lo ya particionado no mueve nada */
    VERIFICAR(particionar(&l, &caja, MPI_COMM_WORLD) == 0);
    Resumen r2 = resumir(&l);
    VERIFICAR(r2.n == r.n && r2.suma_id == r.suma_id);
    liberar_locales(&l);
}

/* La caja global es la misma que calcular_caja sobre todas las partículas */
static void prueba_caja_global(int procesos) {
    Locales l;
    repartir_inicial(&l, 1, procesos);
    Caja g = caja_global(l.p.pos, l.p.n, MPI_COMM_WORLD);
    double *todas = malloc(sizeof(double) * 3 * N_TOTAL);
    int costo;
    for (int i = 0; i < N_TOTAL; i++) particula(i, &todas[3 * i], &costo);
    Caja c = calcular_caja(todas, N_TOTAL);
    VERIFICAR(g.lado == c.lado && g.origen[0] == c.origen[0] && g.origen[1] == c.origen[1] &&
              g.origen[2] == c.origen[2]);
    free(todas);
    liberar_locales(&l);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int procesos;
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &procesos);

    prueba_caja_global(procesos);
    Resumen r;
    prueba_particion(procesos, &r);
    prueba_independiente_del_inicio(procesos, r);

    int fallas_total = 0, pruebas_total = 0;
    MPI_Reduce(&fallas, &fallas_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&pruebas, &pruebas_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rango == 0) {
        if (fallas_total)
            printf("test_particion con %d procesos: %d de %d verificaciones FALLARON\n", procesos, fallas_total,
                   pruebas_total);
        else
            printf("OK: test_particion con %d procesos, %d verificaciones\n", procesos, pruebas_total);
    }
    MPI_Finalize();
    return fallas_total ? 1 : 0;
}
