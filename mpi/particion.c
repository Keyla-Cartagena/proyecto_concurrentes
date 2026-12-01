#include "particion.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Una clave más grande que cualquier clave Morton de 63 bits. */
#define CLAVE_FIN (1ULL << 63)

int reservar_locales(Locales *l, int capacidad) {
    memset(l, 0, sizeof(*l));
    if (capacidad < 1) capacidad = 1;
    if (reservar_particulas(&l->p, capacidad) != 0) return -1;
    l->id = malloc(sizeof(int) * (size_t)capacidad);
    l->costo = malloc(sizeof(int) * (size_t)capacidad);
    l->clave = malloc(sizeof(uint64_t) * (size_t)capacidad);
    if (!l->id || !l->costo || !l->clave) {
        liberar_locales(l);
        fprintf(stderr, "error: sin memoria\n");
        return -1;
    }
    l->capacidad = capacidad;
    l->p.n = 0;
    return 0;
}

void liberar_locales(Locales *l) {
    liberar_particulas(&l->p);
    free(l->id);
    free(l->costo);
    free(l->clave);
    memset(l, 0, sizeof(*l));
}

Caja caja_global(const double *pos, int n, MPI_Comm comm) {
    double minimo[3] = {DBL_MAX, DBL_MAX, DBL_MAX};
    double maximo[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = pos[3 * i + c];
            if (v < minimo[c]) minimo[c] = v;
            if (v > maximo[c]) maximo[c] = v;
        }
    }
    /* MIN y MAX no dependen del orden en que se combinan: la caja es la
     * misma con cualquier número de procesos. */
    MPI_Allreduce(MPI_IN_PLACE, minimo, 3, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, maximo, 3, MPI_DOUBLE, MPI_MAX, comm);

    /* El mismo cubo que calcular_caja (c_common/morton.c) */
    double lado = 0.0;
    for (int c = 0; c < 3; c++) {
        if (maximo[c] - minimo[c] > lado) lado = maximo[c] - minimo[c];
    }
    if (lado == 0.0) lado = 1.0;
    Caja caja;
    for (int c = 0; c < 3; c++) caja.origen[c] = minimo[c];
    caja.lado = lado;
    return caja;
}

int ordenar_por_claves_actuales(Locales *l) {
    int n = l->p.n;
    if (n <= 0) return 0;
    int *indices = malloc(sizeof(int) * (size_t)n);
    int *aux = malloc(sizeof(int) * (size_t)n);
    if (!indices || !aux) {
        free(indices);
        free(aux);
        fprintf(stderr, "error: sin memoria\n");
        return -1;
    }
    for (int i = 0; i < n; i++) indices[i] = i;
    /* Radix sort: ordena l->clave y deja en indices[k] de dónde vino cada una */
    int error = ordenar_por_clave(l->clave, indices, n) != 0 || permutar_particulas(&l->p, indices) != 0;
    if (!error) {
        /* id y costo viajan con su partícula */
        for (int k = 0; k < n; k++) aux[k] = l->id[indices[k]];
        memcpy(l->id, aux, sizeof(int) * (size_t)n);
        for (int k = 0; k < n; k++) aux[k] = l->costo[indices[k]];
        memcpy(l->costo, aux, sizeof(int) * (size_t)n);
    }
    free(indices);
    free(aux);
    return error ? -1 : 0;
}

int ordenar_locales(Locales *l, Caja caja) {
    calcular_claves(l->p.pos, l->p.n, caja, l->clave);
    return ordenar_por_claves_actuales(l);
}

/* Primera posición k con clave[k] >= valor (búsqueda binaria; clave ordenada). */
static int primera_mayor_o_igual(const uint64_t *clave, int n, uint64_t valor) {
    int izq = 0, der = n;
    while (izq < der) {
        int medio = izq + (der - izq) / 2;
        if (clave[medio] < valor)
            izq = medio + 1;
        else
            der = medio;
    }
    return izq;
}

void calcular_separadores(const uint64_t *clave, const int *costo, int n, uint64_t *separador, MPI_Comm comm) {
    int procesos;
    MPI_Comm_size(comm, &procesos);
    int s = procesos - 1; /* número de separadores */
    if (s == 0) return;

    /* acum[k] = costo local de las primeras k partículas (las k claves más pequeñas) */
    int64_t *acum = malloc(sizeof(int64_t) * (size_t)(n + 1));
    uint64_t *bajo = malloc(sizeof(uint64_t) * (size_t)s);
    uint64_t *alto = malloc(sizeof(uint64_t) * (size_t)s);
    int64_t *debajo = malloc(sizeof(int64_t) * (size_t)s);
    acum[0] = 0;
    for (int k = 0; k < n; k++) acum[k + 1] = acum[k] + costo[k];

    int64_t total = acum[n];
    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT64_T, MPI_SUM, comm);

    /* Para cada separador r (1..P-1) se busca la clave más pequeña c tal que
     *     P * costo_global(claves < c) >= r * total
     * (todo en enteros: el resultado no depende del redondeo). La respuesta
     * está en [0, 2^63], y cada ronda parte el intervalo a la mitad. */
    for (int j = 0; j < s; j++) {
        bajo[j] = 0;
        alto[j] = CLAVE_FIN;
    }
    for (int ronda = 0; ronda < 64; ronda++) {
        /* Costo LOCAL por debajo de cada candidato (el punto medio) */
        for (int j = 0; j < s; j++) {
            uint64_t medio = bajo[j] + (alto[j] - bajo[j]) / 2;
            debajo[j] = acum[primera_mayor_o_igual(clave, n, medio)];
        }
        /* Costo GLOBAL: la suma de los locales. Todos los procesos reciben el
         * mismo resultado, así que todos mueven bajo y alto igual. */
        MPI_Allreduce(MPI_IN_PLACE, debajo, s, MPI_INT64_T, MPI_SUM, comm);
        for (int j = 0; j < s; j++) {
            uint64_t medio = bajo[j] + (alto[j] - bajo[j]) / 2;
            if ((int64_t)procesos * debajo[j] >= (int64_t)(j + 1) * total)
                alto[j] = medio; /* medio ya alcanza: la respuesta es medio o menor */
            else
                bajo[j] = medio + 1; /* no alcanza: la respuesta es mayor */
        }
    }
    for (int j = 0; j < s; j++) separador[j] = bajo[j];

    free(acum);
    free(bajo);
    free(alto);
    free(debajo);
}

int redistribuir(Locales *l, const uint64_t *separador, MPI_Comm comm) {
    int procesos;
    MPI_Comm_size(comm, &procesos);
    int n = l->p.n;

    int *env = calloc((size_t)procesos, sizeof(int));     /* cuántas mando a cada proceso */
    int *rec = calloc((size_t)procesos, sizeof(int));     /* cuántas recibo de cada uno */
    int *desp_env = calloc((size_t)procesos, sizeof(int));
    int *desp_rec = calloc((size_t)procesos, sizeof(int));
    int *env3 = calloc((size_t)procesos, sizeof(int));    /* lo mismo x3 (pos y vel) */
    int *rec3 = calloc((size_t)procesos, sizeof(int));
    int *desp_env3 = calloc((size_t)procesos, sizeof(int));
    int *desp_rec3 = calloc((size_t)procesos, sizeof(int));

    /* Las claves locales están ordenadas: lo del proceso r es el tramo
     * [primera >= separador[r-1], primera >= separador[r]). */
    int inicio = 0;
    for (int r = 0; r < procesos; r++) {
        int fin = (r == procesos - 1) ? n : primera_mayor_o_igual(l->clave, n, separador[r]);
        env[r] = fin - inicio;
        desp_env[r] = inicio;
        inicio = fin;
    }
    MPI_Alltoall(env, 1, MPI_INT, rec, 1, MPI_INT, comm);

    int total = 0;
    for (int r = 0; r < procesos; r++) {
        desp_rec[r] = total;
        total += rec[r];
        env3[r] = 3 * env[r];
        rec3[r] = 3 * rec[r];
        desp_env3[r] = 3 * desp_env[r];
        desp_rec3[r] = 3 * desp_rec[r];
    }

    Locales nuevas;
    int error = reservar_locales(&nuevas, total) != 0;
    int error_global = 0;
    MPI_Allreduce(&error, &error_global, 1, MPI_INT, MPI_MAX, comm);
    if (!error_global) {
        nuevas.p.n = total;
        MPI_Alltoallv(l->p.pos, env3, desp_env3, MPI_DOUBLE, nuevas.p.pos, rec3, desp_rec3, MPI_DOUBLE, comm);
        MPI_Alltoallv(l->p.vel, env3, desp_env3, MPI_DOUBLE, nuevas.p.vel, rec3, desp_rec3, MPI_DOUBLE, comm);
        MPI_Alltoallv(l->p.masa, env, desp_env, MPI_DOUBLE, nuevas.p.masa, rec, desp_rec, MPI_DOUBLE, comm);
        MPI_Alltoallv(l->id, env, desp_env, MPI_INT, nuevas.id, rec, desp_rec, MPI_INT, comm);
        MPI_Alltoallv(l->costo, env, desp_env, MPI_INT, nuevas.costo, rec, desp_rec, MPI_INT, comm);
        MPI_Alltoallv(l->clave, env, desp_env, MPI_UINT64_T, nuevas.clave, rec, desp_rec, MPI_UINT64_T, comm);
        liberar_locales(l);
        *l = nuevas;
        /* Lo que llega de cada proceso viene ordenado, pero lo de procesos
         * distintos se intercala: se vuelve a ordenar por clave. */
        error = ordenar_por_claves_actuales(l) != 0;
    } else if (!error) {
        liberar_locales(&nuevas);
    }

    free(env);
    free(rec);
    free(desp_env);
    free(desp_rec);
    free(env3);
    free(rec3);
    free(desp_env3);
    free(desp_rec3);
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, comm);
    return error || error_global ? -1 : 0;
}

int particionar(Locales *l, Caja *caja, MPI_Comm comm) {
    int procesos;
    MPI_Comm_size(comm, &procesos);
    *caja = caja_global(l->p.pos, l->p.n, comm);
    int error = ordenar_locales(l, *caja) != 0;
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_INT, MPI_MAX, comm);
    if (error) return -1;

    uint64_t *separador = malloc(sizeof(uint64_t) * (size_t)procesos);
    calcular_separadores(l->clave, l->costo, l->p.n, separador, comm);
    int r = redistribuir(l, separador, comm);
    free(separador);
    return r;
}
