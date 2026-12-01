#ifndef LET_H
#define LET_H

#include <mpi.h>

#include "octree.h"
#include "particion.h"

/*
 * Locally Essential Tree (LET).
 *
 * Después de la partición, cada proceso tiene solo sus partículas y construye
 * su árbol LOCAL (con la caja global, así sus celdas coinciden con las del
 * árbol completo). Para calcular sus fuerzas le faltan las partículas de los
 * demás, pero NO las necesita todas: desde lejos, una celda remota entera se
 * puede ver como una sola masa en su centro de masa.
 *
 * Cada proceso decide qué necesitan los OTROS de su árbol. Para el proceso q
 * conoce solo la caja que encierra las partículas de q (MPI_Allgather) y
 * recorre su árbol local:
 *
 *   - si la celda cumple el criterio lado / d < theta para TODOS los puntos de
 *     la caja de q (d = distancia mínima del centro de masa a esa caja), q la
 *     usará como una sola masa: se envía su centro de masa y su masa;
 *   - si no lo cumple y es una hoja, se envían sus partículas una por una;
 *   - si no, se baja a sus hijos.
 *
 * Esos "cuerpos" (pseudo-partículas: posición y masa) viajan con un solo
 * MPI_Alltoallv. Nadie recibe el árbol completo: solo la parte que le es
 * esencial. Con theta = 0 ninguna celda cumple el criterio y cada proceso
 * recibe todas las partículas: el resultado es la suma directa.
 *
 * Con los cuerpos recibidos, cada proceso arma un árbol con sus partículas +
 * los cuerpos remotos y lo recorre solo para SUS partículas, con el mismo
 * código de c_common/fuerzas.c.
 */

/* Tiempo acumulado en cada fase (segundos), para el desglose. */
typedef struct {
    double particion; /* caja global, claves, separadores y Alltoallv de partículas */
    double arbol;     /* árbol local */
    double let;       /* elegir los cuerpos para cada proceso + Alltoallv */
    double fuerzas;   /* árbol con los cuerpos remotos + recorrido */
    double mover;     /* kicks y drift */
    long cuerpos_recibidos; /* suma de cuerpos remotos recibidos en todos los pasos */
} TiemposMPI;

/* Cuerpos que este proceso debe enviar a cada uno de los demás, a partir de
 * su árbol local y de las cajas de los demás (6 doubles por proceso:
 * mín x y z, máx x y z; un proceso sin partículas tiene mín > máx).
 * Deja en *pos (3 por cuerpo) y *masa los cuerpos, agrupados por destino, y
 * en cuantos[q] cuántos van al proceso q. Devuelve 0 si todo salió bien. */
int elegir_cuerpos(const Octree *arbol, const Particulas *p, const double *cajas, int yo, int procesos,
                   double theta, double **pos, double **masa, int *cuantos);

/*
 * Aceleraciones de las partículas locales con el LET. Las partículas deben
 * estar ya particionadas y ordenadas por clave (particionar). Deja acc en el
 * mismo orden que l (3 por partícula) y actualiza l->costo con las
 * interacciones de cada una (el peso de la siguiente partición).
 */
int fuerzas_let(Locales *l, Caja caja, double theta, double eps, int prof_max, double *acc, TiemposMPI *t,
                MPI_Comm comm);

#endif
