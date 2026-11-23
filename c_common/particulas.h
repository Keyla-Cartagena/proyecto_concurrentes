#ifndef PARTICULAS_H
#define PARTICULAS_H

/*
 * Partículas guardadas como arreglos planos (no un struct por partícula):
 *
 *   pos[3*i + 0], pos[3*i + 1], pos[3*i + 2]  ->  x, y, z de la partícula i
 *   vel[3*i + c]                               ->  vx, vy, vz
 *   masa[i]
 *
 * Así los datos quedan contiguos en memoria (mejor uso de caché), se copian
 * a la GPU o se envían por MPI con una sola operación.
 */
typedef struct {
    int n;
    double *pos;
    double *vel;
    double *masa;
} Particulas;

/* Lee un archivo de N filas x 7 columnas (x y z vx vy vz m).
 * Devuelve 0 si todo salió bien y -1 si hubo un error (ya impreso). */
int leer_particulas(const char *ruta, Particulas *p);

/* Escribe N filas x 3 columnas (ax ay az) con 17 cifras significativas. */
int escribir_aceleraciones(const char *ruta, const double *acc, int n);

/* Escribe N filas x 7 columnas (x y z vx vy vz m), el mismo formato de
 * entrada, con 17 cifras significativas. Si `orden` no es NULL, la partícula
 * k se escribe en la fila orden[k] (para devolver el orden del archivo). */
int escribir_particulas(const char *ruta, const Particulas *p, const int *orden);

/* Reserva arreglos para n partículas (sin inicializar). */
int reservar_particulas(Particulas *p, int n);

void liberar_particulas(Particulas *p);

#endif
