#include "let.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fuerzas.h"
#include "tiempo.h"

/* Arreglo de cuerpos que crece según hace falta */
typedef struct {
    double *pos;
    double *masa;
    int n, capacidad;
} ListaCuerpos;

static int agregar_cuerpo(ListaCuerpos *l, const double x[3], double m) {
    if (l->n == l->capacidad) {
        int cap = l->capacidad ? 2 * l->capacidad : 1024;
        double *pos = realloc(l->pos, sizeof(double) * 3 * (size_t)cap);
        if (!pos) return -1;
        l->pos = pos;
        double *masa = realloc(l->masa, sizeof(double) * (size_t)cap);
        if (!masa) return -1;
        l->masa = masa;
        l->capacidad = cap;
    }
    for (int c = 0; c < 3; c++) l->pos[3 * l->n + c] = x[c];
    l->masa[l->n] = m;
    l->n++;
    return 0;
}

/* Distancia al cuadrado de un punto a una caja (0 si el punto está dentro). */
static double distancia2_a_caja(const double x[3], const double *caja) {
    double d2 = 0.0;
    for (int c = 0; c < 3; c++) {
        double d = 0.0;
        if (x[c] < caja[c]) d = caja[c] - x[c];               /* antes del mínimo */
        else if (x[c] > caja[3 + c]) d = x[c] - caja[3 + c];  /* después del máximo */
        d2 += d * d;
    }
    return d2;
}

int elegir_cuerpos(const Octree *a, const Particulas *p, const double *cajas, int yo, int procesos,
                   double theta, double **pos, double **masa, int *cuantos) {
    ListaCuerpos lista = {0};
    double theta2 = theta * theta;
    int error = 0;

    for (int q = 0; q < procesos && !error; q++) {
        int antes = lista.n;
        const double *caja_q = &cajas[6 * q];
        int vacio = caja_q[0] > caja_q[3]; /* el proceso q no tiene partículas */
        if (q != yo && !vacio && a->num_nodos > 0) {
            /* Recorrido del árbol local con pila explícita, como en fuerzas.c */
            int pila[PILA_MAX];
            int tope = 0;
            pila[tope++] = 0;
            while (tope > 0 && !error) {
                int nodo = pila[--tope];
                const double *com = &a->com[3 * nodo];
                double s = a->lado[nodo];
                /* Si el criterio se cumple para el punto de la caja de q más
                 * cercano, se cumple para todas las partículas de q. */
                if (s * s < theta2 * distancia2_a_caja(com, caja_q)) {
                    error = agregar_cuerpo(&lista, com, a->masa[nodo]);
                } else if (es_hoja(a, nodo)) {
                    for (int j = a->inicio[nodo]; j < a->fin[nodo] && !error; j++)
                        error = agregar_cuerpo(&lista, &p->pos[3 * j], p->masa[j]);
                } else {
                    for (int o = 0; o < 8; o++) {
                        int h = a->hijos[8 * nodo + o];
                        if (h != -1) pila[tope++] = h;
                    }
                }
            }
        }
        cuantos[q] = lista.n - antes;
    }
    if (error) {
        free(lista.pos);
        free(lista.masa);
        fprintf(stderr, "error: sin memoria al elegir los cuerpos del LET\n");
        return -1;
    }
    *pos = lista.pos;
    *masa = lista.masa;
    return 0;
}

/* Caja que encierra las partículas locales (mín > máx si no hay ninguna). */
static void caja_local(const Particulas *p, double caja[6]) {
    for (int c = 0; c < 3; c++) {
        caja[c] = DBL_MAX;
        caja[3 + c] = -DBL_MAX;
    }
    for (int i = 0; i < p->n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = p->pos[3 * i + c];
            if (v < caja[c]) caja[c] = v;
            if (v > caja[3 + c]) caja[3 + c] = v;
        }
    }
}

int fuerzas_let(Locales *l, Caja caja, double theta, double eps, int prof_max, double *acc, TiemposMPI *t,
                MPI_Comm comm) {
    int yo, procesos;
    MPI_Comm_rank(comm, &yo);
    MPI_Comm_size(comm, &procesos);
    int n = l->p.n;
    int error = 0;

    /* ---- 1. Árbol local (las claves ya están calculadas y ordenadas) ---- */
    double t0 = segundos();
    Octree local = {0};
    if (n > 0) error = construir_octree(&local, &l->p, l->clave, caja, prof_max) != 0;
    double t1 = segundos();

    /* ---- 2. LET: qué necesita cada proceso de mi árbol, y enviarlo ---- */
    double mi_caja[6];
    caja_local(&l->p, mi_caja);
    double *cajas = malloc(sizeof(double) * 6 * (size_t)procesos);
    MPI_Allgather(mi_caja, 6, MPI_DOUBLE, cajas, 6, MPI_DOUBLE, comm);

    int *env = calloc((size_t)procesos, sizeof(int));
    int *rec = calloc((size_t)procesos, sizeof(int));
    int *desp_env = calloc((size_t)procesos, sizeof(int));
    int *desp_rec = calloc((size_t)procesos, sizeof(int));
    int *env3 = calloc((size_t)procesos, sizeof(int));
    int *rec3 = calloc((size_t)procesos, sizeof(int));
    int *desp_env3 = calloc((size_t)procesos, sizeof(int));
    int *desp_rec3 = calloc((size_t)procesos, sizeof(int));
    double *pos_env = NULL, *masa_env = NULL;
    if (!error) error = elegir_cuerpos(&local, &l->p, cajas, yo, procesos, theta, &pos_env, &masa_env, env) != 0;
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, comm);

    int n_rem = 0;
    Particulas todas = {0}; /* mis partículas seguidas de los cuerpos remotos */
    if (!error) {
        MPI_Alltoall(env, 1, MPI_INT, rec, 1, MPI_INT, comm);
        int total_env = 0;
        for (int q = 0; q < procesos; q++) {
            desp_env[q] = total_env;
            total_env += env[q];
            desp_rec[q] = n_rem;
            n_rem += rec[q];
            env3[q] = 3 * env[q];
            rec3[q] = 3 * rec[q];
            desp_env3[q] = 3 * desp_env[q];
            desp_rec3[q] = 3 * desp_rec[q];
        }
        error = reservar_particulas(&todas, n + n_rem > 0 ? n + n_rem : 1) != 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, comm);
    if (!error) {
        todas.n = n + n_rem;
        memcpy(todas.pos, l->p.pos, sizeof(double) * 3 * (size_t)n);
        memcpy(todas.masa, l->p.masa, sizeof(double) * (size_t)n);
        memset(todas.vel, 0, sizeof(double) * 3 * (size_t)todas.n);
        /* Los cuerpos recibidos quedan después de mis n partículas */
        MPI_Alltoallv(pos_env, env3, desp_env3, MPI_DOUBLE, todas.pos + 3 * n, rec3, desp_rec3, MPI_DOUBLE, comm);
        MPI_Alltoallv(masa_env, env, desp_env, MPI_DOUBLE, todas.masa + n, rec, desp_rec, MPI_DOUBLE, comm);
    }
    double t2 = segundos();

    /* ---- 3. Árbol con mis partículas + cuerpos remotos, y recorrido ---- */
    uint64_t *claves = NULL;
    int *indices = NULL;
    Octree completo = {0};
    if (!error && todas.n > 0) {
        claves = malloc(sizeof(uint64_t) * (size_t)todas.n);
        indices = malloc(sizeof(int) * (size_t)todas.n);
        error = !claves || !indices;
        if (!error) {
            calcular_claves(todas.pos, todas.n, caja, claves);
            for (int k = 0; k < todas.n; k++) indices[k] = k;
            error = ordenar_por_clave(claves, indices, todas.n) != 0 || permutar_particulas(&todas, indices) != 0 ||
                    construir_octree(&completo, &todas, claves, caja, prof_max) != 0;
        }
        if (!error) {
            /* Solo se recorre para MIS partículas: la que quedó en la posición
             * k vino de indices[k]; si es < n, es mi partícula indices[k]. */
            for (int k = 0; k < todas.n; k++) {
                int i = indices[k];
                if (i >= n) continue; /* cuerpo remoto: no se le calcula fuerza */
                l->costo[i] = aceleracion_particula(&completo, &todas, k, theta, eps, &acc[3 * i]);
            }
        }
    }
    double t3 = segundos();
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, comm);

    if (t) {
        t->arbol += t1 - t0;
        t->let += t2 - t1;
        t->fuerzas += t3 - t2;
        t->cuerpos_recibidos += n_rem;
    }

    liberar_octree(&local);
    liberar_octree(&completo);
    liberar_particulas(&todas);
    free(claves);
    free(indices);
    free(cajas);
    free(pos_env);
    free(masa_env);
    free(env);
    free(rec);
    free(desp_env);
    free(desp_rec);
    free(env3);
    free(rec3);
    free(desp_env3);
    free(desp_rec3);
    return error ? -1 : 0;
}
