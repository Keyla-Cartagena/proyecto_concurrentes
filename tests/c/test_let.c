/*
 * Pruebas del Locally Essential Tree (mpi/let.c).
 * Correr con varios procesos desde mpi/:  make test
 *
 * Todos los procesos generan las mismas N partículas (mitad uniforme, mitad en
 * un cúmulo denso) y cada uno calcula, por su cuenta, la referencia con la
 * versión secuencial de c_common sobre TODAS las partículas. Luego se reparten,
 * se particionan y se calculan las fuerzas con el LET, y cada proceso compara
 * las de sus partículas con la referencia.
 */

#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fuerzas.h"
#include "let.h"
#include "particion.h"

static int fallas = 0;
static int pruebas = 0;
static int rango = 0;
static int procesos = 1;

#define VERIFICAR(cond)                                                                         \
    do {                                                                                        \
        pruebas++;                                                                              \
        if (!(cond)) {                                                                          \
            fallas++;                                                                           \
            fprintf(stderr, "FALLA (proceso %d) %s:%d: %s\n", rango, __FILE__, __LINE__, #cond); \
        }                                                                                       \
    } while (0)

#define N 4000
#define EPS 0.01
#define PROF 21

static double aleatorio(uint64_t *estado) {
    *estado = *estado * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(*estado >> 11) / (double)(1ULL << 53);
}

static void generar(Particulas *p) {
    reservar_particulas(p, N);
    p->n = N;
    uint64_t estado = 2024;
    for (int i = 0; i < N; i++) {
        int denso = i % 2 == 0;
        for (int c = 0; c < 3; c++) {
            double u = aleatorio(&estado);
            p->pos[3 * i + c] = denso ? 0.6 + 0.05 * u : u;
            p->vel[3 * i + c] = 0.0;
        }
        p->masa[i] = (0.5 + aleatorio(&estado)) / N;
    }
}

/* Aceleraciones secuenciales (c_common) de todas las partículas, devueltas
 * en el orden ORIGINAL (fila i del arreglo generado). */
static void referencia(const Particulas *original, double theta, double *acc_original) {
    Particulas p;
    reservar_particulas(&p, N);
    p.n = N;
    memcpy(p.pos, original->pos, sizeof(double) * 3 * N);
    memcpy(p.vel, original->vel, sizeof(double) * 3 * N);
    memcpy(p.masa, original->masa, sizeof(double) * N);
    uint64_t *claves = malloc(sizeof(uint64_t) * N);
    int *indices = malloc(sizeof(int) * N);
    double *acc = malloc(sizeof(double) * 3 * N);
    Caja caja = calcular_caja(p.pos, N);
    calcular_claves(p.pos, N, caja, claves);
    for (int i = 0; i < N; i++) indices[i] = i;
    ordenar_por_clave(claves, indices, N);
    permutar_particulas(&p, indices);
    Octree arbol = {0};
    construir_octree(&arbol, &p, claves, caja, PROF);
    calcular_aceleraciones(&arbol, &p, theta, EPS, acc, NULL);
    for (int k = 0; k < N; k++)
        for (int c = 0; c < 3; c++) acc_original[3 * indices[k] + c] = acc[3 * k + c];
    liberar_octree(&arbol);
    liberar_particulas(&p);
    free(claves);
    free(indices);
    free(acc);
}

static double error_relativo(const double *a, const double *ref) {
    double dx = a[0] - ref[0], dy = a[1] - ref[1], dz = a[2] - ref[2];
    return sqrt(dx * dx + dy * dy + dz * dz) / sqrt(ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2]);
}

static int comparar_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Reparte por bloques, particiona y calcula con el LET. Deja en err[k] el
 * error relativo de cada partícula local contra acc_ref (orden original) y
 * devuelve cuántas tiene este proceso. */
static int fuerzas_mpi_contra(const Particulas *todas, double theta, const double *acc_ref, double *err,
                              int *identicas, long *recibidos) {
    Locales l;
    reservar_locales(&l, N);
    int n = 0;
    for (int i = 0; i < N; i++) {
        if ((int)((int64_t)i * procesos / N) != rango) continue;
        for (int c = 0; c < 3; c++) {
            l.p.pos[3 * n + c] = todas->pos[3 * i + c];
            l.p.vel[3 * n + c] = 0.0;
        }
        l.p.masa[n] = todas->masa[i];
        l.id[n] = i;
        l.costo[n] = 1;
        n++;
    }
    l.p.n = n;

    Caja caja;
    VERIFICAR(particionar(&l, &caja, MPI_COMM_WORLD) == 0);
    double *acc = malloc(sizeof(double) * 3 * (size_t)(l.p.n > 0 ? l.p.n : 1));
    TiemposMPI t = {0};
    VERIFICAR(fuerzas_let(&l, caja, theta, EPS, PROF, acc, &t, MPI_COMM_WORLD) == 0);

    *identicas = 1;
    int costos_ok = 1;
    for (int k = 0; k < l.p.n; k++) {
        const double *ref = &acc_ref[3 * l.id[k]];
        err[k] = error_relativo(&acc[3 * k], ref);
        if (acc[3 * k] != ref[0] || acc[3 * k + 1] != ref[1] || acc[3 * k + 2] != ref[2]) *identicas = 0;
        if (l.costo[k] < 1) costos_ok = 0;
    }
    VERIFICAR(costos_ok);
    *recibidos = t.cuerpos_recibidos;
    int m = l.p.n;
    free(acc);
    liberar_locales(&l);
    return m;
}

/* Junta en el proceso 0 los errores de todos y devuelve mediana, p99 y máximo */
static void estadisticas(const double *err, int m, double res[3]) {
    int *cuantos = malloc(sizeof(int) * (size_t)procesos);
    int *desp = malloc(sizeof(int) * (size_t)procesos);
    MPI_Gather(&m, 1, MPI_INT, cuantos, 1, MPI_INT, 0, MPI_COMM_WORLD);
    double *todos = NULL;
    if (rango == 0) {
        int total = 0;
        for (int q = 0; q < procesos; q++) {
            desp[q] = total;
            total += cuantos[q];
        }
        todos = malloc(sizeof(double) * (size_t)total);
    }
    MPI_Gatherv(err, m, MPI_DOUBLE, todos, cuantos, desp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rango == 0) {
        qsort(todos, N, sizeof(double), comparar_double);
        res[0] = todos[N / 2];
        res[1] = todos[(int)(0.99 * N)];
        res[2] = todos[N - 1];
    }
    MPI_Bcast(res, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    free(todos);
    free(cuantos);
    free(desp);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &procesos);

    Particulas todas;
    generar(&todas);
    double *directa = malloc(sizeof(double) * 3 * N);  /* theta = 0: suma directa */
    double *bh = malloc(sizeof(double) * 3 * N);       /* secuencial con theta = 0.5 */
    referencia(&todas, 0.0, directa);
    referencia(&todas, 0.5, bh);
    double *err = malloc(sizeof(double) * N);
    int identicas;
    long recibidos;

    /* 1. theta = 0: el LET manda todas las partículas y da la suma directa */
    int m = fuerzas_mpi_contra(&todas, 0.0, directa, err, &identicas, &recibidos);
    double e0[3];
    estadisticas(err, m, e0);
    VERIFICAR(e0[2] < 1e-12);

    /* 2. theta = 0.5: el error contra la suma directa es del mismo orden que
     *    el de la versión secuencial */
    m = fuerzas_mpi_contra(&todas, 0.5, directa, err, &identicas, &recibidos);
    double e5[3];
    estadisticas(err, m, e5);
    double es[3];
    for (int i = 0; i < N; i++) err[i] = error_relativo(&bh[3 * i], &directa[3 * i]);
    if (rango == 0) {
        qsort(err, N, sizeof(double), comparar_double);
        es[0] = err[N / 2];
        es[1] = err[(int)(0.99 * N)];
        es[2] = err[N - 1];
    }
    MPI_Bcast(es, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    VERIFICAR(e5[0] < 1.5 * es[0]);
    VERIFICAR(e5[1] < 1.5 * es[1]);

    /* 3. Con un proceso no hay cuerpos remotos: idéntico bit a bit a la secuencial */
    m = fuerzas_mpi_contra(&todas, 0.5, bh, err, &identicas, &recibidos);
    double ed[3];
    estadisticas(err, m, ed);
    if (procesos == 1) {
        VERIFICAR(identicas);
        VERIFICAR(recibidos == 0);
    }
    long recibidos_total = recibidos;
    MPI_Allreduce(MPI_IN_PLACE, &recibidos_total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    /* 4. Con theta = 0.5 cada proceso recibe mucho menos que todo el resto */
    if (procesos > 1) VERIFICAR(recibidos_total < (long)(procesos - 1) * N);

    int fallas_total = 0, pruebas_total = 0;
    MPI_Reduce(&fallas, &fallas_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&pruebas, &pruebas_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rango == 0) {
        printf("  P=%d: theta=0 err máx %.1e | theta=0.5 mediana/p99 %.2e/%.2e (secuencial %.2e/%.2e) | "
               "contra secuencial máx %.1e | cuerpos recibidos por proceso %.0f de %d\n",
               procesos, e0[2], e5[0], e5[1], es[0], es[1], ed[2], (double)recibidos_total / procesos, N);
        if (fallas_total)
            printf("test_let con %d procesos: %d de %d verificaciones FALLARON\n", procesos, fallas_total,
                   pruebas_total);
        else
            printf("OK: test_let con %d procesos, %d verificaciones\n", procesos, pruebas_total);
    }
    free(directa);
    free(bh);
    free(err);
    liberar_particulas(&todas);
    MPI_Finalize();
    return fallas_total ? 1 : 0;
}
