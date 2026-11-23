#include "simulacion.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "fuerzas.h"
#include "morton.h"
#include "tiempo.h"

int calcular_fuerzas(Particulas *p, int *orden, Octree *arbol, double *acc, int *costo, double theta, double eps,
                     int prof_max, TiemposFase *t) {
    int n = p->n;
    uint64_t *claves = malloc(sizeof(uint64_t) * (size_t)n);
    int *indices = malloc(sizeof(int) * (size_t)n);
    int *orden_nuevo = malloc(sizeof(int) * (size_t)n);
    if (!claves || !indices || !orden_nuevo) {
        fprintf(stderr, "error: sin memoria\n");
        free(claves);
        free(indices);
        free(orden_nuevo);
        return -1;
    }

    /* ---- Fase: caja, claves Morton, ordenamiento y permutación ----
     * Las partículas se movieron, así que la caja y las claves cambian.
     * Como ya estaban casi ordenadas (se mueven poco en un paso), esto es
     * parecido a reordenar un arreglo casi ordenado. */
    double t0 = segundos();
    Caja caja = calcular_caja(p->pos, n);
    calcular_claves(p->pos, n, caja, claves);
    for (int i = 0; i < n; i++) indices[i] = i;
    int error = ordenar_por_clave(claves, indices, n) != 0 || permutar_particulas(p, indices) != 0;
    if (!error) {
        /* La partícula que ahora está en k estaba en indices[k], y esa era
         * la orden[indices[k]] del archivo original. */
#pragma omp parallel for schedule(static)
        for (int k = 0; k < n; k++) orden_nuevo[k] = orden[indices[k]];
#pragma omp parallel for schedule(static)
        for (int k = 0; k < n; k++) orden[k] = orden_nuevo[k];
    }
    double t1 = segundos();

    /* ---- Fase: construcción del octree ---- */
    if (!error) {
        liberar_octree(arbol);
        error = construir_octree(arbol, p, claves, caja, prof_max) != 0;
    }
    double t2 = segundos();

    /* ---- Fase: recorrido ---- */
    if (!error) calcular_aceleraciones(arbol, p, theta, eps, acc, costo);
    double t3 = segundos();

    if (t) {
        t->orden += t1 - t0;
        t->arbol += t2 - t1;
        t->fuerzas += t3 - t2;
    }
    free(claves);
    free(indices);
    free(orden_nuevo);
    return error ? -1 : 0;
}

/* kick y drift: cada componente es independiente; static porque todas
 * cuestan lo mismo */
void kick(Particulas *p, const double *acc, double h) {
#pragma omp parallel for schedule(static)
    for (int k = 0; k < 3 * p->n; k++) p->vel[k] += acc[k] * h;
}

void drift(Particulas *p, double h) {
#pragma omp parallel for schedule(static)
    for (int k = 0; k < 3 * p->n; k++) p->pos[k] += p->vel[k] * h;
}

int paso_leapfrog(Particulas *p, int *orden, Octree *arbol, double *acc, int *costo, double theta, double eps,
                  int prof_max, double dt, TiemposFase *t) {
    double t0 = segundos();
    kick(p, acc, dt / 2);
    drift(p, dt);
    double t1 = segundos();

    /* Aquí cambia el orden de las partículas; `acc` se recalcula entero en el
     * orden nuevo, así que no hace falta permutar las aceleraciones viejas. */
    if (calcular_fuerzas(p, orden, arbol, acc, costo, theta, eps, prof_max, t) != 0) return -1;

    double t2 = segundos();
    kick(p, acc, dt / 2);
    double t3 = segundos();
    if (t) t->mover += (t1 - t0) + (t3 - t2);
    return 0;
}

double energia_cinetica(const Particulas *p) {
    double k = 0.0;
    for (int i = 0; i < p->n; i++) {
        const double *v = &p->vel[3 * i];
        k += 0.5 * p->masa[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    return k;
}

double energia_potencial_directa(const Particulas *p, double eps) {
    double eps2 = eps * eps;
    double u = 0.0;
    /* Triangular (la fila i tiene n-i-1 pares): dynamic para repartir parejo.
     * La suma en paralelo cambia el orden de redondeo (~1e-16 relativo). */
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : u)
    for (int i = 0; i < p->n; i++) {
        const double *ri = &p->pos[3 * i];
        double ui = 0.0; /* suma parcial por partícula: menos error de redondeo */
        for (int j = i + 1; j < p->n; j++) {
            double dx = p->pos[3 * j] - ri[0];
            double dy = p->pos[3 * j + 1] - ri[1];
            double dz = p->pos[3 * j + 2] - ri[2];
            ui += p->masa[j] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        u -= p->masa[i] * ui;
    }
    return u;
}
