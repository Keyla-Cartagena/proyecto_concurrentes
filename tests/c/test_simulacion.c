/*
 * Pruebas del integrador leapfrog KDK y de la energía.
 * Compilar y correr desde secuencial/:  make test
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "octree.h"
#include "particulas.h"
#include "simulacion.h"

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

/* Simulación completa: fuerzas iniciales + `pasos` pasos de leapfrog. */
static void simular(Particulas *p, int *orden, double theta, double eps, double dt, int pasos) {
    Octree arbol = {0};
    double *acc = malloc(sizeof(double) * 3 * p->n);
    calcular_fuerzas(p, orden, &arbol, acc, NULL, theta, eps, 21, NULL);
    for (int s = 0; s < pasos; s++) paso_leapfrog(p, orden, &arbol, acc, NULL, theta, eps, 21, dt, NULL);
    liberar_octree(&arbol);
    free(acc);
}

static double energia(const Particulas *p, double eps) {
    return energia_cinetica(p) + energia_potencial_directa(p, eps);
}

static void prueba_energia_dos_cuerpos(void) {
    /* Dos masas iguales a distancia 1: U = -m1 m2 / sqrt(1 + eps^2), K = 1/2 m v^2 */
    Particulas p;
    reservar_particulas(&p, 2);
    double datos[2][7] = {{0, 0, 0, 0, 0, 0, 0.5}, {1, 0, 0, 0, 2, 0, 0.5}};
    for (int i = 0; i < 2; i++) {
        for (int c = 0; c < 3; c++) {
            p.pos[3 * i + c] = datos[i][c];
            p.vel[3 * i + c] = datos[i][3 + c];
        }
        p.masa[i] = datos[i][6];
    }
    double eps = 0.1;
    VERIFICAR(fabs(energia_cinetica(&p) - 1.0) < 1e-15);
    VERIFICAR(fabs(energia_potencial_directa(&p, eps) - (-0.25 / sqrt(1.01))) < 1e-15);
    liberar_particulas(&p);
}

static void prueba_orbita_circular(void) {
    /* Dos masas de 0.5 separadas a = 0.5 giran en un círculo alrededor del
     * centro de masa. Cada una está a a/2 del centro; la gravedad m/a^2 es la
     * fuerza centrípeta v^2/(a/2), así que v = sqrt(m / (2a)).
     * Después de un período T = 2*pi*(a/2)/v deben volver al punto de partida. */
    double m = 0.5, a = 0.5;
    double v = sqrt(m / (2 * a));
    double periodo = 2 * M_PI * (a / 2) / v;
    int pasos = 2000;

    Particulas p;
    reservar_particulas(&p, 2);
    double inicio[6] = {0.5 - a / 2, 0.5, 0.5, 0.5 + a / 2, 0.5, 0.5};
    for (int k = 0; k < 6; k++) {
        p.pos[k] = inicio[k];
        p.vel[k] = 0;
    }
    p.vel[1] = -v; /* partícula 0 baja en y */
    p.vel[4] = +v; /* partícula 1 sube en y */
    p.masa[0] = p.masa[1] = m;
    int orden[2] = {0, 1};

    double e0 = energia(&p, 0.0);
    simular(&p, orden, 0.5, 0.0, periodo / pasos, pasos);
    double e1 = energia(&p, 0.0);

    double desvio = 0.0;
    for (int k = 0; k < 2; k++) {
        int original = orden[k];
        for (int c = 0; c < 3; c++) {
            double d = fabs(p.pos[3 * k + c] - inicio[3 * original + c]);
            if (d > desvio) desvio = d;
        }
    }
    printf("  órbita circular: desvío tras un período %.2e, error de energía %.2e\n", desvio, fabs(e1 - e0) / fabs(e0));
    VERIFICAR(desvio < 1e-4);                     /* error O(dt^2) en la fase */
    VERIFICAR(fabs(e1 - e0) / fabs(e0) < 1e-6);   /* la órbita circular conserva bien la energía */
    liberar_particulas(&p);
}

/* Cúmulo de n partículas con masas distintas (para seguir el orden) y velocidades pequeñas */
static void llenar_cumulo(Particulas *p, int n) {
    reservar_particulas(p, n);
    double masa_total = 0;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            p->pos[3 * i + c] = 0.3 + 0.4 * azar();
            p->vel[3 * i + c] = 0.2 * (azar() - 0.5);
        }
        p->masa[i] = 1.0 + i; /* masa distinta para cada partícula */
        masa_total += p->masa[i];
    }
    for (int i = 0; i < n; i++) p->masa[i] /= masa_total;
}

static void prueba_orden_se_conserva(void) {
    /* Tras varios pasos las partículas se reordenan por Morton; `orden` debe
     * seguir diciendo de qué fila del archivo vino cada una (se comprueba con
     * la masa, que no cambia y es distinta para cada partícula). */
    int n = 800;
    Particulas p, original;
    llenar_cumulo(&p, n);
    llenar_cumulo(&original, n);
    for (int k = 0; k < 3 * n; k++) original.pos[k] = p.pos[k];
    for (int i = 0; i < n; i++) original.masa[i] = p.masa[i];

    int *orden = malloc(sizeof(int) * n);
    for (int k = 0; k < n; k++) orden[k] = k;
    simular(&p, orden, 0.5, 0.01, 0.001, 20);

    int bien = 1;
    for (int k = 0; k < n; k++) {
        if (p.masa[k] != original.masa[orden[k]]) bien = 0;
    }
    VERIFICAR(bien);
    free(orden);
    liberar_particulas(&p);
    liberar_particulas(&original);
}

static void prueba_reversibilidad(void) {
    /* Leapfrog es reversible: avanzar P pasos, invertir las velocidades y
     * avanzar otros P pasos devuelve las partículas al inicio (salvo redondeo). */
    int n = 600, pasos = 50;
    Particulas p;
    llenar_cumulo(&p, n);
    double *inicio = malloc(sizeof(double) * 3 * n);
    for (int k = 0; k < 3 * n; k++) inicio[k] = p.pos[k];
    int *orden = malloc(sizeof(int) * n);
    for (int k = 0; k < n; k++) orden[k] = k;

    simular(&p, orden, 0.5, 0.01, 0.001, pasos);
    for (int k = 0; k < 3 * n; k++) p.vel[k] = -p.vel[k];
    simular(&p, orden, 0.5, 0.01, 0.001, pasos);

    double desvio = 0.0;
    for (int k = 0; k < n; k++) {
        for (int c = 0; c < 3; c++) {
            double d = fabs(p.pos[3 * k + c] - inicio[3 * orden[k] + c]);
            if (d > desvio) desvio = d;
        }
    }
    printf("  reversibilidad (%d pasos ida y vuelta): desvío máximo %.2e\n", pasos, desvio);
    VERIFICAR(desvio < 1e-10);
    free(inicio);
    free(orden);
    liberar_particulas(&p);
}

/* Error relativo de energía de un cúmulo de 1000 partículas tras `pasos` pasos de dt. */
static double error_energia(double theta, double dt, int pasos) {
    int n = 1000;
    double eps = 0.01;
    srand(5); /* siempre el mismo cúmulo */
    Particulas p;
    llenar_cumulo(&p, n);
    int *orden = malloc(sizeof(int) * n);
    for (int k = 0; k < n; k++) orden[k] = k;

    double e0 = energia(&p, eps);
    simular(&p, orden, theta, eps, dt, pasos);
    double error = fabs(energia(&p, eps) - e0) / fabs(e0);
    free(orden);
    liberar_particulas(&p);
    return error;
}

static void prueba_energia_segundo_orden(void) {
    /* Con theta = 0 las fuerzas son exactas y el único error es el del
     * integrador. Leapfrog es de SEGUNDO orden: con la mitad de dt (y el doble
     * de pasos, mismo tiempo simulado) el error debe bajar unas 4 veces. */
    double e1 = error_energia(0.0, 0.001, 100);
    double e2 = error_energia(0.0, 0.0005, 200);
    printf("  energía theta=0, 100 pasos dt=0.001: %.2e | 200 pasos dt=0.0005: %.2e | cociente %.2f\n", e1, e2,
           e1 / e2);
    VERIFICAR(e1 < 1e-4);
    VERIFICAR(e1 / e2 > 3.0 && e1 / e2 < 5.0);
}

static void prueba_energia_con_arbol(void) {
    /* Con theta = 0.5 la fuerza aproximada no es exactamente la derivada de la
     * energía potencial exacta, y el árbol cambia en cada paso. Eso deja un
     * error "piso" que NO baja al reducir dt (medido: ~4e-4 aquí, ~1e-3 en
     * Plummer y dos cúmulos). Se exige que siga siendo pequeño. */
    double e1 = error_energia(0.5, 0.001, 100);
    double e2 = error_energia(0.5, 0.0005, 200);
    printf("  energía theta=0.5, 100 pasos dt=0.001: %.2e | 200 pasos dt=0.0005: %.2e\n", e1, e2);
    VERIFICAR(e1 < 2e-3);
    VERIFICAR(e2 < 2e-3);
}

int main(void) {
    srand(5);
    prueba_energia_dos_cuerpos();
    prueba_orbita_circular();
    prueba_orden_se_conserva();
    prueba_reversibilidad();
    prueba_energia_segundo_orden();
    prueba_energia_con_arbol();

    if (fallas == 0) {
        printf("OK: %d verificaciones pasaron\n", pruebas);
        return 0;
    }
    printf("%d de %d verificaciones fallaron\n", fallas, pruebas);
    return 1;
}
