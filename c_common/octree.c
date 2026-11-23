#include "octree.h"

#include <stdio.h>
#include <stdlib.h>

/* Agrega un nodo vacío al final de los arreglos (agrandándolos si hace falta)
 * y devuelve su número, o -1 si no hay memoria. */
static int nuevo_nodo(Octree *a) {
    if (a->num_nodos == a->capacidad) {
        int cap = 2 * a->capacidad;
        int *hijos = realloc(a->hijos, sizeof(int) * 8 * (size_t)cap);
        int *inicio = realloc(a->inicio, sizeof(int) * (size_t)cap);
        int *fin = realloc(a->fin, sizeof(int) * (size_t)cap);
        double *masa = realloc(a->masa, sizeof(double) * (size_t)cap);
        double *com = realloc(a->com, sizeof(double) * 3 * (size_t)cap);
        double *centro = realloc(a->centro, sizeof(double) * 3 * (size_t)cap);
        double *lado = realloc(a->lado, sizeof(double) * (size_t)cap);
        if (hijos) a->hijos = hijos;
        if (inicio) a->inicio = inicio;
        if (fin) a->fin = fin;
        if (masa) a->masa = masa;
        if (com) a->com = com;
        if (centro) a->centro = centro;
        if (lado) a->lado = lado;
        if (!hijos || !inicio || !fin || !masa || !com || !centro || !lado) return -1;
        a->capacidad = cap;
    }
    int id = a->num_nodos++;
    for (int o = 0; o < 8; o++) a->hijos[8 * id + o] = -1;
    return id;
}

/*
 * Crea el nodo de la celda que contiene las partículas [inicio, fin) y, si
 * tiene más de una, crea sus hijos recursivamente.
 *
 * Como las claves están ordenadas, las partículas de cada octante hijo forman
 * un tramo seguido: basta con recorrer el tramo una vez y cortarlo donde
 * cambia el octante (los 3 bits de la clave que corresponden a este nivel).
 *
 * Al volver de los hijos se calculan la masa y el centro de masa del nodo
 * (de abajo hacia arriba: primero las hojas, al final la raíz).
 */
static int construir_nodo(Octree *a, const Particulas *p, const uint64_t *claves, int inicio, int fin, int nivel,
                          const double centro[3], double lado) {
    int id = nuevo_nodo(a);
    if (id < 0) return -1;
    a->inicio[id] = inicio;
    a->fin[id] = fin;
    a->lado[id] = lado;
    for (int c = 0; c < 3; c++) a->centro[3 * id + c] = centro[c];

    int hoja = (fin - inicio <= 1) || (nivel >= a->max_profundidad);

    if (!hoja) {
        int k = inicio;
        while (k < fin) {
            int o = octante_en_nivel(claves[k], nivel);
            int corte = k;
            while (corte < fin && octante_en_nivel(claves[corte], nivel) == o) corte++;

            /* Centro del hijo: el bit x del octante dice si va a la mitad alta (+) o baja (-) en x, etc. */
            double centro_hijo[3] = {
                centro[0] + ((o & 4) ? 0.25 : -0.25) * lado,
                centro[1] + ((o & 2) ? 0.25 : -0.25) * lado,
                centro[2] + ((o & 1) ? 0.25 : -0.25) * lado,
            };
            int hijo = construir_nodo(a, p, claves, k, corte, nivel + 1, centro_hijo, lado / 2.0);
            if (hijo < 0) return -1;
            a->hijos[8 * id + o] = hijo; /* ojo: después de la llamada; los arreglos pudieron moverse */
            k = corte;
        }
    }

    /* ---- Masa y centro de masa (de abajo hacia arriba) ---- */
    double m = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    if (hoja) {
        for (int i = inicio; i < fin; i++) {
            m += p->masa[i];
            cx += p->masa[i] * p->pos[3 * i + 0];
            cy += p->masa[i] * p->pos[3 * i + 1];
            cz += p->masa[i] * p->pos[3 * i + 2];
        }
    } else {
        for (int o = 0; o < 8; o++) {
            int h = a->hijos[8 * id + o];
            if (h == -1) continue;
            m += a->masa[h];
            cx += a->masa[h] * a->com[3 * h + 0];
            cy += a->masa[h] * a->com[3 * h + 1];
            cz += a->masa[h] * a->com[3 * h + 2];
        }
    }
    a->masa[id] = m;
    a->com[3 * id + 0] = cx / m;
    a->com[3 * id + 1] = cy / m;
    a->com[3 * id + 2] = cz / m;
    return id;
}

int construir_octree(Octree *a, const Particulas *p, const uint64_t *claves, Caja caja, int max_profundidad) {
    if (max_profundidad < 1 || max_profundidad > MORTON_NIVELES) {
        fprintf(stderr, "error: la profundidad máxima debe estar entre 1 y %d\n", MORTON_NIVELES);
        return -1;
    }

    /* Un árbol con hojas de 1 partícula tiene del orden de N a 2N nodos;
     * se empieza con 2N y se agranda si hace falta. */
    a->num_nodos = 0;
    a->capacidad = 2 * p->n + 1;
    a->max_profundidad = max_profundidad;
    a->hijos = malloc(sizeof(int) * 8 * (size_t)a->capacidad);
    a->inicio = malloc(sizeof(int) * (size_t)a->capacidad);
    a->fin = malloc(sizeof(int) * (size_t)a->capacidad);
    a->masa = malloc(sizeof(double) * (size_t)a->capacidad);
    a->com = malloc(sizeof(double) * 3 * (size_t)a->capacidad);
    a->centro = malloc(sizeof(double) * 3 * (size_t)a->capacidad);
    a->lado = malloc(sizeof(double) * (size_t)a->capacidad);
    if (!a->hijos || !a->inicio || !a->fin || !a->masa || !a->com || !a->centro || !a->lado) {
        fprintf(stderr, "error: sin memoria para el octree\n");
        liberar_octree(a);
        return -1;
    }

    double centro_raiz[3];
    for (int c = 0; c < 3; c++) centro_raiz[c] = caja.origen[c] + caja.lado / 2.0;

    if (construir_nodo(a, p, claves, 0, p->n, 0, centro_raiz, caja.lado) < 0) {
        fprintf(stderr, "error: sin memoria construyendo el octree\n");
        liberar_octree(a);
        return -1;
    }
    return 0;
}

static int profundidad_desde(const Octree *a, int nodo) {
    int maxima = 0;
    for (int o = 0; o < 8; o++) {
        int h = a->hijos[8 * nodo + o];
        if (h != -1) {
            int d = 1 + profundidad_desde(a, h);
            if (d > maxima) maxima = d;
        }
    }
    return maxima;
}

int profundidad_octree(const Octree *a) { return a->num_nodos > 0 ? profundidad_desde(a, 0) : 0; }

void liberar_octree(Octree *a) {
    free(a->hijos);
    free(a->inicio);
    free(a->fin);
    free(a->masa);
    free(a->com);
    free(a->centro);
    free(a->lado);
    a->hijos = a->inicio = a->fin = NULL;
    a->masa = a->com = a->centro = a->lado = NULL;
    a->num_nodos = a->capacidad = 0;
}
