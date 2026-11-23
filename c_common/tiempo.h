#ifndef TIEMPO_H
#define TIEMPO_H

#include <time.h>

/* Segundos desde un punto fijo; la resta de dos llamadas da el tiempo
 * transcurrido real (de reloj de pared), que es lo que se mide en el informe. */
static inline double segundos(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

#endif
