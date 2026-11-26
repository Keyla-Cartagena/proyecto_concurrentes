#include "morton.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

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
     * cuesta O(N), así que el total es O(N), sin comparaciones.
     *
     * En paralelo (OpenMP), cada hilo t toma un BLOQUE CONTIGUO del arreglo:
     *   1. cuenta las claves de su bloque en su propio histograma hist[t][b]
     *   2. un hilo calcula dónde empieza cada (valor b, hilo t): después de
     *      todas las claves con valor menor y de las de valor b de los hilos
     *      anteriores. Así se respeta el orden original entre claves iguales
     *      (el ordenamiento sigue siendo ESTABLE) y el resultado es el mismo
     *      con cualquier número de hilos.
     *   3. cada hilo coloca su bloque, en orden, en sus posiciones: nadie
     *      escribe donde escribe otro, no hay carreras.
     * Sin -fopenmp hay un solo "hilo" y es el algoritmo secuencial de siempre. */
    uint64_t *claves_aux = malloc(sizeof(uint64_t) * (size_t)n);
    int *indices_aux = malloc(sizeof(int) * (size_t)n);
    int max_hilos = 1;
#ifdef _OPENMP
    max_hilos = omp_get_max_threads();
#endif
    int *hist = malloc(sizeof(int) * 256 * (size_t)max_hilos); /* hist[256*t + b] */
    if (!claves_aux || !indices_aux || !hist) {
        fprintf(stderr, "error: sin memoria para ordenar\n");
        free(claves_aux);
        free(indices_aux);
        free(hist);
        return -1;
    }

#pragma omp parallel num_threads(max_hilos)
    {
        int t = 0, num_hilos = 1;
#ifdef _OPENMP
        t = omp_get_thread_num();
        num_hilos = omp_get_num_threads();
#endif
        int ini = (int)((long)n * t / num_hilos);
        int fin = (int)((long)n * (t + 1) / num_hilos);
        int *mio = &hist[256 * t];

        for (int byte = 0; byte < 8; byte++) {
            int desplazamiento = 8 * byte;
            /* Los dos arreglos se turnan como origen y destino (sin memcpy).
             * Con 8 pasadas, el resultado final queda en `claves` e `indices`. */
            const uint64_t *src_c = (byte % 2 == 0) ? claves : claves_aux;
            const int *src_i = (byte % 2 == 0) ? indices : indices_aux;
            uint64_t *dst_c = (byte % 2 == 0) ? claves_aux : claves;
            int *dst_i = (byte % 2 == 0) ? indices_aux : indices;

            /* 1. Histograma del bloque propio */
            for (int b = 0; b < 256; b++) mio[b] = 0;
            for (int i = ini; i < fin; i++) mio[(src_c[i] >> desplazamiento) & 0xff]++;
#pragma omp barrier

            /* 2. Inicio de cada (valor, hilo): suma de prefijos recorriendo
             *    valor por valor y, dentro de cada valor, hilo por hilo */
#pragma omp single
            {
                int suma = 0;
                for (int b = 0; b < 256; b++) {
                    for (int h = 0; h < num_hilos; h++) {
                        int c = hist[256 * h + b];
                        hist[256 * h + b] = suma;
                        suma += c;
                    }
                }
            } /* barrera implícita: nadie coloca antes de tener sus posiciones */

            /* 3. Colocar el bloque propio, en orden (estable) */
            for (int i = ini; i < fin; i++) {
                int destino = mio[(src_c[i] >> desplazamiento) & 0xff]++;
                dst_c[destino] = src_c[i];
                dst_i[destino] = src_i[i];
            }
#pragma omp barrier /* la pasada siguiente lee lo que escribieron todos */
        }
    }

    free(claves_aux);
    free(indices_aux);
    free(hist);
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
