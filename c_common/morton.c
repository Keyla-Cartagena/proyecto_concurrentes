#include "morton.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Caja calcular_caja(const double *pos, int n) {
    double minimo[3] = {DBL_MAX, DBL_MAX, DBL_MAX};
    double maximo[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    /* Cada hilo calcula su mínimo y máximo y OpenMP los combina al final */
#pragma omp parallel for schedule(static) reduction(min : minimo[:3]) reduction(max : maximo[:3])
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double v = pos[3 * i + c];
            if (v < minimo[c]) minimo[c] = v;
            if (v > maximo[c]) maximo[c] = v;
        }
    }

    /* Un CUBO (mismo lado en los 3 ejes) para que todas las celdas del
     * octree sean cubos y el criterio lado/distancia valga igual en x, y, z. */
    double lado = 0.0;
    for (int c = 0; c < 3; c++) {
        if (maximo[c] - minimo[c] > lado) lado = maximo[c] - minimo[c];
    }
    if (lado == 0.0) lado = 1.0; /* todas las partículas en el mismo punto */

    Caja caja;
    for (int c = 0; c < 3; c++) caja.origen[c] = minimo[c];
    caja.lado = lado;
    return caja;
}

uint64_t expandir_bits(uint32_t v) {
    /* Truco clásico de "números mágicos": cada línea separa grupos de bits
     * a la mitad de distancia que la anterior, hasta dejar 2 ceros entre bits. */
    uint64_t x = v & 0x1fffff; /* solo 21 bits */
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2) & 0x1249249249249249ULL;
    return x;
}

static uint32_t cuantizar(double valor, double origen, double lado) {
    double t = (valor - origen) / lado; /* 0 .. 1 */
    double q = t * (double)(1u << MORTON_BITS);
    if (q < 0.0) return 0;
    if (q >= (double)MORTON_MAX) return MORTON_MAX; /* el punto máximo cae en la última celda */
    return (uint32_t)q;
}

uint64_t clave_morton(const double *punto, Caja caja) {
    uint64_t x = expandir_bits(cuantizar(punto[0], caja.origen[0], caja.lado));
    uint64_t y = expandir_bits(cuantizar(punto[1], caja.origen[1], caja.lado));
    uint64_t z = expandir_bits(cuantizar(punto[2], caja.origen[2], caja.lado));
    return (x << 2) | (y << 1) | z;
}

void calcular_claves(const double *pos, int n, Caja caja, uint64_t *claves) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) claves[i] = clave_morton(&pos[3 * i], caja);
}

int ordenar_por_clave(uint64_t *claves, int *indices, int n) {
    /* Radix sort LSD: 8 pasadas, cada una ordena por 8 bits (un byte),
     * empezando por el byte menos significativo. Cada pasada es estable y
     * cuesta O(N), así que el total es O(N), sin comparaciones. */
    uint64_t *claves_aux = malloc(sizeof(uint64_t) * (size_t)n);
    int *indices_aux = malloc(sizeof(int) * (size_t)n);
    if (!claves_aux || !indices_aux) {
        fprintf(stderr, "error: sin memoria para ordenar\n");
        free(claves_aux);
        free(indices_aux);
        return -1;
    }

    for (int byte = 0; byte < 8; byte++) {
        int desplazamiento = 8 * byte;

        /* 1. Contar cuántas claves tienen cada valor (0..255) en este byte */
        int conteo[256] = {0};
        for (int i = 0; i < n; i++) conteo[(claves[i] >> desplazamiento) & 0xff]++;

        /* 2. Suma acumulada: dónde empieza cada valor en el arreglo de salida */
        int inicio[256];
        int suma = 0;
        for (int b = 0; b < 256; b++) {
            inicio[b] = suma;
            suma += conteo[b];
        }

        /* 3. Colocar cada clave en su lugar (en orden: así es estable) */
        for (int i = 0; i < n; i++) {
            int b = (claves[i] >> desplazamiento) & 0xff;
            int destino = inicio[b]++;
            claves_aux[destino] = claves[i];
            indices_aux[destino] = indices[i];
        }

        memcpy(claves, claves_aux, sizeof(uint64_t) * (size_t)n);
        memcpy(indices, indices_aux, sizeof(int) * (size_t)n);
    }

    free(claves_aux);
    free(indices_aux);
    return 0;
}

int permutar_particulas(Particulas *p, const int *indices) {
    Particulas copia;
    if (reservar_particulas(&copia, p->n) != 0) return -1;

#pragma omp parallel for schedule(static)
    for (int k = 0; k < p->n; k++) {
        int i = indices[k]; /* la k-ésima en orden Morton era la i-ésima original */
        for (int c = 0; c < 3; c++) {
            copia.pos[3 * k + c] = p->pos[3 * i + c];
            copia.vel[3 * k + c] = p->vel[3 * i + c];
        }
        copia.masa[k] = p->masa[i];
    }

    liberar_particulas(p);
    *p = copia;
    return 0;
}
