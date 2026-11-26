/*
 * Pruebas del octree: estructura, tramos de partículas, geometría, masa y
 * centro de masa. Compilar y correr desde secuencial/:  make test
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

/* Ordena las partículas por Morton y construye el árbol, como hace main.c */
static void preparar(Particulas *p, Octree *a, int prof_max) {
    uint64_t *claves = malloc(sizeof(uint64_t) * p->n);
    int *orden = malloc(sizeof(int) * p->n);
    Caja caja = calcular_caja(p->pos, p->n);
    calcular_claves(p->pos, p->n, caja, claves);
    for (int i = 0; i < p->n; i++) orden[i] = i;
    ordenar_por_clave(claves, orden, p->n);
    permutar_particulas(p, orden);
    VERIFICAR(construir_octree(a, p, claves, caja, prof_max) == 0);
    free(claves);
    free(orden);
}

/* Revisa recursivamente que cada nodo sea coherente. Devuelve cuántas
 * partículas hay en las hojas debajo de `nodo`. */
static int revisar_nodo(const Octree *a, const Particulas *p, int nodo, int nivel, int *errores) {
    int ini = a->inicio[nodo], fin = a->fin[nodo];
    double lado = a->lado[nodo];
    const double *centro = &a->centro[3 * nodo];
    double tol = 1e-9 * lado;

    if (fin <= ini) (*errores)++; /* ningún nodo vacío */

    if (es_hoja(a, nodo)) {
        /* Hoja: 1 partícula, o varias solo en la profundidad máxima */
        if (fin - ini > 1 && nivel < a->max_profundidad) (*errores)++;
        /* Cada partícula está dentro del cubo de su hoja */
        for (int i = ini; i < fin; i++) {
            for (int c = 0; c < 3; c++) {
                if (fabs(p->pos[3 * i + c] - centro[c]) > lado / 2 + tol) (*errores)++;
            }
        }
        return fin - ini;
    }

    /* Nodo interno: los hijos cubren su tramo, en orden y sin huecos */
    int esperado = ini, total = 0;
    double masa = 0.0;
    for (int o = 0; o < 8; o++) {
        int h = a->hijos[8 * nodo + o];
        if (h == -1) continue;
        if (a->inicio[h] != esperado) (*errores)++;
        esperado = a->fin[h];
        if (fabs(a->lado[h] - lado / 2) > tol) (*errores)++;
        /* centro del hijo desplazado un cuarto de lado según el octante */
        double dx = ((o & 4) ? 0.25 : -0.25) * lado;
        double dy = ((o & 2) ? 0.25 : -0.25) * lado;
        double dz = ((o & 1) ? 0.25 : -0.25) * lado;
        if (fabs(a->centro[3 * h] - (centro[0] + dx)) > tol || fabs(a->centro[3 * h + 1] - (centro[1] + dy)) > tol ||
            fabs(a->centro[3 * h + 2] - (centro[2] + dz)) > tol)
            (*errores)++;
        masa += a->masa[h];
        total += revisar_nodo(a, p, h, nivel + 1, errores);
    }
    if (esperado != fin) (*errores)++;
    if (fabs(masa - a->masa[nodo]) > 1e-12 * a->masa[nodo]) (*errores)++;
    return total;
}

/* Masa y centro de masa de un tramo, calculados directamente */
static void masa_y_com(const Particulas *p, int ini, int fin, double *m, double com[3]) {
    *m = 0;
    com[0] = com[1] = com[2] = 0;
    for (int i = ini; i < fin; i++) {
        *m += p->masa[i];
        for (int c = 0; c < 3; c++) com[c] += p->masa[i] * p->pos[3 * i + c];
    }
    for (int c = 0; c < 3; c++) com[c] /= *m;
}

static void prueba_distribucion(const char *nombre, int n, int tipo) {
    Particulas p;
    reservar_particulas(&p, n);
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = azar();
            if (tipo == 1 && i < 0.95 * n) v = 0.5 + 0.01 * (v - 0.5); /* concentrado */
            p.pos[3 * i + c] = v;
            p.vel[3 * i + c] = 0;
        }
        p.masa[i] = (tipo == 2) ? (1.0 + azar()) / n : 1.0 / n; /* tipo 2: masas distintas */
    }

    Octree a;
    preparar(&p, &a, 21);
    int errores = 0;
    int en_hojas = revisar_nodo(&a, &p, 0, 0, &errores);
    if (errores) fprintf(stderr, "  %s: %d errores de estructura\n", nombre, errores);
    VERIFICAR(errores == 0);
    VERIFICAR(en_hojas == n); /* cada partícula está en exactamente una hoja */

    /* Raíz: masa total y centro de masa global */
    double m, com[3];
    masa_y_com(&p, 0, n, &m, com);
    VERIFICAR(fabs(a.masa[0] - m) < 1e-12 * m);
    VERIFICAR(fabs(a.com[0] - com[0]) < 1e-12 && fabs(a.com[1] - com[1]) < 1e-12 && fabs(a.com[2] - com[2]) < 1e-12);

    /* Centro de masa de TODOS los nodos comparado con el cálculo directo */
    int com_bien = 1;
    for (int nodo = 0; nodo < a.num_nodos; nodo++) {
        masa_y_com(&p, a.inicio[nodo], a.fin[nodo], &m, com);
        for (int c = 0; c < 3; c++) {
            if (fabs(a.com[3 * nodo + c] - com[c]) > 1e-12) com_bien = 0;
        }
    }
    VERIFICAR(com_bien);

    printf("  %-12s N=%6d  nodos=%7d  profundidad=%d\n", nombre, n, a.num_nodos, profundidad_octree(&a));
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_un_punto_por_octante(void) {
    Particulas p;
    reservar_particulas(&p, 8);
    for (int o = 0; o < 8; o++) {
        p.pos[3 * o] = (o & 4) ? 0.9 : 0.1;
        p.pos[3 * o + 1] = (o & 2) ? 0.9 : 0.1;
        p.pos[3 * o + 2] = (o & 1) ? 0.9 : 0.1;
        p.masa[o] = 1.0;
    }
    Octree a;
    preparar(&p, &a, 21);
    VERIFICAR(a.num_nodos == 9); /* raíz + 8 hojas */
    int ocho_hojas = 1;
    for (int o = 0; o < 8; o++) {
        int h = a.hijos[o];
        if (h == -1 || !es_hoja(&a, h) || a.fin[h] - a.inicio[h] != 1) ocho_hojas = 0;
    }
    VERIFICAR(ocho_hojas);
    VERIFICAR(fabs(a.com[0] - 0.5) < 1e-15 && fabs(a.masa[0] - 8.0) < 1e-15);
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_coincidentes(int prof_max) {
    /* 5 partículas en el mismo punto y 1 lejos: sin profundidad máxima la
     * subdivisión no terminaría nunca */
    Particulas p;
    reservar_particulas(&p, 6);
    for (int i = 0; i < 6; i++) {
        double v = (i < 5) ? 0.3 : 0.9;
        p.pos[3 * i] = p.pos[3 * i + 1] = p.pos[3 * i + 2] = v;
        p.masa[i] = 1.0;
    }
    Octree a;
    preparar(&p, &a, prof_max);
    VERIFICAR(profundidad_octree(&a) <= prof_max);
    int hoja_con_5 = 0;
    for (int nodo = 0; nodo < a.num_nodos; nodo++) {
        if (es_hoja(&a, nodo) && a.fin[nodo] - a.inicio[nodo] == 5) hoja_con_5 = 1;
    }
    VERIFICAR(hoja_con_5);
    int errores = 0;
    VERIFICAR(revisar_nodo(&a, &p, 0, 0, &errores) == 6);
    VERIFICAR(errores == 0);
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_profundidad_limitada(void) {
    int n = 2000;
    Particulas p;
    reservar_particulas(&p, n);
    for (int i = 0; i < 3 * n; i++) p.pos[i] = azar();
    for (int i = 0; i < n; i++) p.masa[i] = 1.0 / n;
    Octree a;
    preparar(&p, &a, 2);
    VERIFICAR(profundidad_octree(&a) == 2);
    VERIFICAR(a.num_nodos <= 1 + 8 + 64);
    int errores = 0;
    VERIFICAR(revisar_nodo(&a, &p, 0, 0, &errores) == n);
    VERIFICAR(errores == 0);
    liberar_octree(&a);
    liberar_particulas(&p);
}

static void prueba_una_particula(void) {
    Particulas p;
    reservar_particulas(&p, 1);
    p.pos[0] = 0.2; p.pos[1] = 0.4; p.pos[2] = 0.6;
    p.masa[0] = 3.0;
    Octree a;
    preparar(&p, &a, 21);
    VERIFICAR(a.num_nodos == 1);
    VERIFICAR(es_hoja(&a, 0));
    /* (3 * 0.4) / 3 no da exactamente 0.4 en punto flotante: se compara con tolerancia */
    VERIFICAR(a.masa[0] == 3.0 && fabs(a.com[1] - 0.4) < 1e-15);
    liberar_octree(&a);
    liberar_particulas(&p);
}

/* Recorre los dos árboles a la vez: misma forma (mismos octantes con hijo) y
 * mismos valores BIT A BIT en cada nodo. La numeración puede ser distinta. */
static int mismos_nodos(const Octree *a, int na, const Octree *b, int nb) {
    if (a->inicio[na] != b->inicio[nb] || a->fin[na] != b->fin[nb]) return 0;
    if (a->masa[na] != b->masa[nb] || a->lado[na] != b->lado[nb]) return 0;
    for (int c = 0; c < 3; c++) {
        if (a->com[3 * na + c] != b->com[3 * nb + c] || a->centro[3 * na + c] != b->centro[3 * nb + c]) return 0;
    }
    for (int o = 0; o < 8; o++) {
        int ha = a->hijos[8 * na + o], hb = b->hijos[8 * nb + o];
        if ((ha == -1) != (hb == -1)) return 0;
        if (ha != -1 && !mismos_nodos(a, ha, b, hb)) return 0;
    }
    return 1;
}

static void prueba_paralelo_igual_a_recursivo(const char *nombre, int n, int tipo, int prof_max) {
    Particulas p;
    reservar_particulas(&p, n);
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = azar();
            if (tipo == 1 && i < 0.95 * n) v = 0.5 + 0.01 * (v - 0.5); /* concentrado */
            if (tipo == 2) v = 0.3;                                       /* todas en el mismo punto */
            p.pos[3 * i + c] = v;
            p.vel[3 * i + c] = 0;
        }
        p.masa[i] = (1.0 + azar()) / n;
    }
    uint64_t *claves = malloc(sizeof(uint64_t) * n);
    int *orden = malloc(sizeof(int) * n);
    Caja caja = calcular_caja(p.pos, n);
    calcular_claves(p.pos, n, caja, claves);
    for (int i = 0; i < n; i++) orden[i] = i;
    ordenar_por_clave(claves, orden, n);
    permutar_particulas(&p, orden);

    Octree paralelo, recursivo;
    VERIFICAR(construir_octree_paralelo(&paralelo, &p, claves, caja, prof_max) == 0);
    VERIFICAR(construir_octree_recursivo(&recursivo, &p, claves, caja, prof_max) == 0);
    printf("  paralelo vs recursivo %-12s prof_max=%2d  nodos %d / %d\n", nombre, prof_max, paralelo.num_nodos,
           recursivo.num_nodos);
    VERIFICAR(paralelo.num_nodos == recursivo.num_nodos);
    VERIFICAR(mismos_nodos(&paralelo, 0, &recursivo, 0));

    free(claves);
    free(orden);
    liberar_octree(&paralelo);
    liberar_octree(&recursivo);
    liberar_particulas(&p);
}

int main(void) {
    srand(7);
    prueba_paralelo_igual_a_recursivo("uniforme", 30000, 0, 21);
    prueba_paralelo_igual_a_recursivo("concentrado", 30000, 1, 21);
    prueba_paralelo_igual_a_recursivo("concentrado", 30000, 1, 4);
    prueba_paralelo_igual_a_recursivo("un punto", 5000, 2, 21);
    prueba_paralelo_igual_a_recursivo("uniforme", 1000, 0, 21); /* N < umbral: camino recursivo */
    prueba_distribucion("uniforme", 20000, 0);
    prueba_distribucion("concentrado", 20000, 1);
    prueba_distribucion("masas varias", 5000, 2);
    prueba_un_punto_por_octante();
    prueba_coincidentes(21);
    prueba_coincidentes(3);
    prueba_profundidad_limitada();
    prueba_una_particula();

    if (fallas == 0) {
        printf("OK: %d verificaciones pasaron\n", pruebas);
        return 0;
    }
    printf("%d de %d verificaciones fallaron\n", fallas, pruebas);
    return 1;
}
