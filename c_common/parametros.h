#ifndef PARAMETROS_H
#define PARAMETROS_H

/* Parámetros de la simulación, todos configurables por línea de comandos
 * para poder cambiarlos en la demo sin recompilar. */
typedef struct {
    const char *entrada;   /* archivo de partículas (N x 7) */
    const char *salida;    /* archivo de aceleraciones (N x 3); NULL = no escribir */
    double theta;          /* criterio de apertura: se aproxima si lado/distancia < theta */
    double eps;            /* suavizado gravitacional */
    double dt;             /* paso de tiempo */
    int pasos;             /* número de pasos de leapfrog; 0 = solo calcular fuerzas */
    int hilos;             /* hilos (OpenMP); lo ignoran las versiones que no lo usan */
    int chunk;             /* tamaño de bloque para schedule(dynamic, chunk) */
    int prof_max;          /* profundidad máxima del octree (1..21) */
} Parametros;

/* Llena `p` con los valores por defecto y luego con lo que venga en argv.
 * Si hay un error o se pide --ayuda, imprime el uso y termina el programa. */
void leer_parametros(int argc, char **argv, Parametros *p);

void imprimir_parametros(const Parametros *p);

#endif
