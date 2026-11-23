/*
 * Pruebas del recorrido Barnes-Hut contra la suma directa O(N^2).
 * Compilar y correr desde secuencial/:  make test
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "fuerzas.h"
#include "morton.h"
#include "octree.h"
#include "particulas.h"

static int fallas = 0;
static int pruebas = 0;

#define VERIFICAR(cond)                                                      \
    do {                                                                     \
        pruebas++;                                                           \
        if (!(cond)) {                                                       \
            fallas++;                                                        \
            fprintf(stderr, "FALLA %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

static double azar(void) { return (double)rand() / ((double)RAND_MAX + 1.0); }

static void preparar(Particulas *p, Octree *a) {
    uint64_t *claves = malloc(sizeof(uint64_t) * p->n);
    int *orden = malloc(sizeof(int) * p->n);
    Caja caja = calcular_caja(p->pos, p->n);
    calcular_claves(p->pos, p->n, caja, claves);
    for (int i = 0; i < p->n; i++) orden[i] = i;
    ordenar_por_clave(claves, orden, p->n);
    permutar_particulas(p, orden);
    construir_octree(a, p, claves, caja, 21);
    free(claves);
    free(orden);
}

/* Suma directa, escrita igual que la fórmula */
static void directa(const Particulas *p, double eps, double *acc) {
    for (int i = 0; i < p->n; i++) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < p->n; j++) {
            if (j == i) continue;
            double dx = p->pos[3 * j] - p->pos[3 * i];
            double dy = p->pos[3 * j + 1] - p->pos[3 * i + 1];
            double dz = p->pos[3 * j + 2] - p->pos[3 * i + 2];
            double d2 = dx * dx + dy * dy + dz * dz + eps * eps;
            double f = p->masa[j] / (d2 * sqrt(d2));
            ax += f * dx;
            ay += f * dy;
            az += f * dz;
        }
        acc[3 * i] = ax;
        acc[3 * i + 1] = ay;
        acc[3 * i + 2] = az;
    }
}

static int comparar_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Errores relativos |a - a_ref| / |a_ref|: devuelve mediana y máximo */
static void errores(const double *acc, const double *ref, int n, double *mediana, double *maximo) {
    double *e = malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) {
        double dx = acc[3 * i] - ref[3 * i], dy = acc[3 * i + 1] - ref[3 * i + 1], dz = acc[3 * i + 2] - ref[3 * i + 2];
        double m = sqrt(ref[3 * i] * ref[3 * i] + ref[3 * i + 1] * ref[3 * i + 1] + ref[3 * i + 2] * ref[3 * i + 2]);
        e[i] = sqrt(dx * dx + dy * dy + dz * dz) / m;
    }
    qsort(e, n, sizeof(double), comparar_double);
    *mediana = e[n / 2];
    *maximo = e[n - 1];
    free(e);
}

static void llenar(Particulas *p, int n, int concentrado) {
    reservar_particulas(p, n);
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = azar();
            if (concentrado && i < 0.9 * n) v = 0.5 + 0.01 * (v - 0.5);
            p->pos[3 * i + c] = v;
            p->vel[3 * i + c] = 0;
        }
        p->masa[i] = 1.0 / n;
    }
}

static void prueba_theta_cero_es_suma_directa(int concentrado) {
    int n = 2000;
    double eps = 0.01;
    Particulas p;
    Octree a;
    llenar(&p, n, concentrado);
    /* dos partículas exactamente en el mismo punto, para probar la hoja con varias */
    for (int c = 0; c < 3; c++) p.pos[3 * 1 + c] = p.pos[3 * 0 + c];
    preparar(&p, &a);

    double *bh = malloc(sizeof(double) * 3 * n), *ref = malloc(sizeof(double) * 3 * n);
    int *costo = malloc(sizeof(int) * n);
    calcular_aceleraciones(&a, &p, 0.0, eps, bh, costo);
    directa(&p, eps, ref);

    double med, max;
    errores(bh, ref, n, &med, &max);
    printf("  theta=0 %-11s mediana %.2e  máximo %.2e\n", concentrado ? "concentrado" : "uniforme", med, max);
    VERIFICAR(max < 1e-12); /* solo difiere el orden de las sumas (redondeo) */

    int todos_n_menos_1 = 1;
    for (int i = 0; i < n; i++) {
        if (costo[i] != n - 1) todos_n_menos_1 = 0;
    }
    VERIFICAR(todos_n_menos_1); /* con theta = 0 cada partícula interactúa con las otras N-1 */

    free(bh);
    free(ref);
    free(costo);
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_error_crece_con_theta(void) {
    int n = 3000;
    double eps = 0.01;
    Particulas p;
    Octree a;
    llenar(&p, n, 0);
    preparar(&p, &a);
    double *bh = malloc(sizeof(double) * 3 * n), *ref = malloc(sizeof(double) * 3 * n);
    int *costo = malloc(sizeof(int) * n);
    directa(&p, eps, ref);

    double thetas[4] = {0.3, 0.5, 0.7, 1.0};
    double mediana_anterior = 0.0, costo_anterior = 1e30;
    for (int t = 0; t < 4; t++) {
        calcular_aceleraciones(&a, &p, thetas[t], eps, bh, costo);
        double med, max;
        errores(bh, ref, n, &med, &max);
        double promedio = 0;
        for (int i = 0; i < n; i++) promedio += costo[i];
        promedio /= n;
        printf("  theta=%.1f  mediana %.2e  máximo %.2e  interacciones %.0f\n", thetas[t], med, max, promedio);
        VERIFICAR(med > mediana_anterior);  /* más theta -> más error */
        VERIFICAR(promedio < costo_anterior); /* más theta -> menos trabajo */
        VERIFICAR(isfinite(max));
        mediana_anterior = med;
        costo_anterior = promedio;
        if (thetas[t] == 0.5) VERIFICAR(med < 1e-2); /* con 0.5 el error típico es menor al 1 % */
    }
    free(bh);
    free(ref);
    free(costo);
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_celda_propia_se_abre(void) {
    /* Con theta enorme casi todo se aproxima, pero la celda que contiene a la
     * partícula debe abrirse siempre. Con 2 partículas la raíz las contiene a
     * ambas: el resultado tiene que ser exacto, no la "atracción hacia el
     * centro de masa común" (que incluiría a la propia partícula). */
    Particulas p;
    reservar_particulas(&p, 2);
    double pos[6] = {0.1, 0.2, 0.3, 0.8, 0.6, 0.4};
    for (int k = 0; k < 6; k++) {
        p.pos[k] = pos[k];
        p.vel[k] = 0;
    }
    p.masa[0] = 1.0;
    p.masa[1] = 2.0;
    Octree a;
    preparar(&p, &a);
    double bh[6], ref[6];
    calcular_aceleraciones(&a, &p, 100.0, 0.01, bh, NULL);
    directa(&p, 0.01, ref);
    int iguales = 1;
    for (int k = 0; k < 6; k++) {
        if (fabs(bh[k] - ref[k]) > 1e-14 * fabs(ref[k]) + 1e-300) iguales = 0;
    }
    VERIFICAR(iguales);
    liberar_octree(&a);
    liberar_particulas(&p);
}

int main(void) {
    srand(11);
    prueba_theta_cero_es_suma_directa(0);
    prueba_theta_cero_es_suma_directa(1);
    prueba_error_crece_con_theta();
    prueba_celda_propia_se_abre();

    if (fallas == 0) {
        printf("OK: %d verificaciones pasaron\n", pruebas);
        return 0;
    }
    printf("%d de %d verificaciones fallaron\n", fallas, pruebas);
    return 1;
}
