#include "octree.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Cambia la capacidad de los arreglos del árbol (realloc con NULL = malloc).
 * Devuelve 0 si todo salió bien y -1 si no hay memoria. */
static int cambiar_capacidad(Octree *a, int cap) {
    int *hijos = realloc(a->hijos, sizeof(int) * 8 * (size_t)cap);
    if (hijos) a->hijos = hijos;
    int *inicio = realloc(a->inicio, sizeof(int) * (size_t)cap);
    if (inicio) a->inicio = inicio;
    int *fin = realloc(a->fin, sizeof(int) * (size_t)cap);
    if (fin) a->fin = fin;
    double *masa = realloc(a->masa, sizeof(double) * (size_t)cap);
    if (masa) a->masa = masa;
    double *com = realloc(a->com, sizeof(double) * 3 * (size_t)cap);
    if (com) a->com = com;
    double *centro = realloc(a->centro, sizeof(double) * 3 * (size_t)cap);
    if (centro) a->centro = centro;
    double *lado = realloc(a->lado, sizeof(double) * (size_t)cap);
    if (lado) a->lado = lado;
    if (!hijos || !inicio || !fin || !masa || !com || !centro || !lado) return -1;
    a->capacidad = cap;
    return 0;
}

/* Deja el árbol vacío con espacio para `capacidad` nodos. */
static int reservar_octree(Octree *a, int capacidad, int max_profundidad) {
    memset(a, 0, sizeof(*a));
    a->max_profundidad = max_profundidad;
    if (cambiar_capacidad(a, capacidad) != 0) {
        liberar_octree(a);
        return -1;
    }
    return 0;
}

/* Toma el siguiente número de nodo del contador `*siguiente` y deja el nodo
 * sin hijos. En la construcción recursiva los arreglos se agrandan si hace
 * falta. En la paralela la capacidad ya es la exacta (se contó antes), así que
 * dentro de una task nunca se agranda nada. Devuelve -1 si no hay memoria. */
static int nuevo_nodo(Octree *a, int *siguiente) {
    if (*siguiente == a->capacidad && cambiar_capacidad(a, 2 * a->capacidad + 1) != 0) return -1;
    int id = (*siguiente)++;
    for (int o = 0; o < 8; o++) a->hijos[8 * id + o] = -1;
    return id;
}

/* Centro del hijo en el octante o: el bit x del octante dice si va a la mitad
 * alta (+) o baja (-) en x, y lo mismo para y, z. */
static void centro_del_hijo(const double centro[3], double lado, int o, double hijo[3]) {
    hijo[0] = centro[0] + ((o & 4) ? 0.25 : -0.25) * lado;
    hijo[1] = centro[1] + ((o & 2) ? 0.25 : -0.25) * lado;
    hijo[2] = centro[2] + ((o & 1) ? 0.25 : -0.25) * lado;
}

/* Masa y centro de masa de un nodo interno a partir de sus hijos (que ya
 * deben tenerlos), sumando en orden de octante. */
static void masa_desde_hijos(Octree *a, int id) {
    double m = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    for (int o = 0; o < 8; o++) {
        int h = a->hijos[8 * id + o];
        if (h == -1) continue;
        m += a->masa[h];
        cx += a->masa[h] * a->com[3 * h + 0];
        cy += a->masa[h] * a->com[3 * h + 1];
        cz += a->masa[h] * a->com[3 * h + 2];
    }
    a->masa[id] = m;
    a->com[3 * id + 0] = cx / m;
    a->com[3 * id + 1] = cy / m;
    a->com[3 * id + 2] = cz / m;
}

static void iniciar_nodo(Octree *a, int id, int inicio, int fin, const double centro[3], double lado) {
    a->inicio[id] = inicio;
    a->fin[id] = fin;
    a->lado[id] = lado;
    for (int c = 0; c < 3; c++) a->centro[3 * id + c] = centro[c];
}

/* Siguiente corte del tramo: las partículas [k, corte) están en el mismo
 * octante `*o` en este nivel. Como las claves están ordenadas, cada octante
 * hijo es un tramo seguido. */
static int siguiente_corte(const uint64_t *claves, int k, int fin, int nivel, int *o) {
    *o = octante_en_nivel(claves[k], nivel);
    int corte = k;
    while (corte < fin && octante_en_nivel(claves[corte], nivel) == *o) corte++;
    return corte;
}

/*
 * Construcción recursiva de la celda [inicio, fin) y todo lo que cuelga de
 * ella. Los nodos se numeran en preorden tomando números de `*siguiente`.
 * Al volver de los hijos se calculan la masa y el centro de masa (de abajo
 * hacia arriba).
 */
static int construir_nodo(Octree *a, const Particulas *p, const uint64_t *claves, int inicio, int fin, int nivel,
                          const double centro[3], double lado, int *siguiente) {
    int id = nuevo_nodo(a, siguiente);
    if (id < 0) return -1;
    iniciar_nodo(a, id, inicio, fin, centro, lado);

    int hoja = (fin - inicio <= 1) || (nivel >= a->max_profundidad);
    if (hoja) {
        double m = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
        for (int i = inicio; i < fin; i++) {
            m += p->masa[i];
            cx += p->masa[i] * p->pos[3 * i + 0];
            cy += p->masa[i] * p->pos[3 * i + 1];
            cz += p->masa[i] * p->pos[3 * i + 2];
        }
        a->masa[id] = m;
        a->com[3 * id + 0] = cx / m;
        a->com[3 * id + 1] = cy / m;
        a->com[3 * id + 2] = cz / m;
        return id;
    }

    for (int k = inicio; k < fin;) {
        int o;
        int corte = siguiente_corte(claves, k, fin, nivel, &o);
        double centro_hijo[3];
        centro_del_hijo(centro, lado, o, centro_hijo);
        int hijo = construir_nodo(a, p, claves, k, corte, nivel + 1, centro_hijo, lado / 2.0, siguiente);
        if (hijo < 0) return -1;
        a->hijos[8 * id + o] = hijo; /* ojo: después de la llamada; los arreglos pudieron moverse */
        k = corte;
    }
    masa_desde_hijos(a, id);
    return id;
}

int construir_octree_recursivo(Octree *a, const Particulas *p, const uint64_t *claves, Caja caja,
                               int max_profundidad) {
    /* Un árbol con hojas de 1 partícula tiene del orden de N a 2N nodos;
     * se empieza con 2N y se agranda si hace falta. */
    if (reservar_octree(a, 2 * p->n + 1, max_profundidad) != 0) {
        fprintf(stderr, "error: sin memoria para el octree\n");
        return -1;
    }
    double centro_raiz[3];
    for (int c = 0; c < 3; c++) centro_raiz[c] = caja.origen[c] + caja.lado / 2.0;
    if (construir_nodo(a, p, claves, 0, p->n, 0, centro_raiz, caja.lado, &a->num_nodos) < 0) {
        fprintf(stderr, "error: sin memoria construyendo el octree\n");
        liberar_octree(a);
        return -1;
    }
    return 0;
}

/* ===================== Construcción en paralelo ===================== */

/* Un subárbol pendiente: un tramo con pocas partículas que se construye con
 * una task de OpenMP, directamente en su lugar del arreglo global. */
typedef struct {
    int inicio, fin, nivel;  /* tramo de partículas y nivel de su raíz */
    double centro[3], lado;  /* cubo de su raíz */
    int padre, octante;      /* nodo del árbol de arriba del que cuelga */
    int num_nodos;           /* cuántos nodos tendrá (fase 2) */
    int desplazamiento;      /* número de su raíz en el arreglo global (fase 3) */
} Subarbol;

typedef struct {
    Subarbol *v;
    int n, cap;
} ListaSubarboles;

static int agregar_subarbol(ListaSubarboles *l, Subarbol s) {
    if (l->n == l->cap) {
        int cap = 2 * l->cap + 16;
        Subarbol *v = realloc(l->v, sizeof(Subarbol) * (size_t)cap);
        if (!v) return -1;
        l->v = v;
        l->cap = cap;
    }
    l->v[l->n++] = s;
    return 0;
}

/*
 * Fase 1 (secuencial): la parte de ARRIBA del árbol. Se parte igual que en
 * construir_nodo, pero un hijo con <= UMBRAL_SUBARBOL partículas (o que ya es
 * hoja por profundidad) no se sigue partiendo: se anota como subárbol
 * pendiente. Son pocos nodos, así que esta fase es rápida.
 */
static int construir_tope(Octree *a, const uint64_t *claves, int inicio, int fin, int nivel, const double centro[3],
                          double lado, ListaSubarboles *pendientes) {
    int id = nuevo_nodo(a, &a->num_nodos);
    if (id < 0) return -1;
    iniciar_nodo(a, id, inicio, fin, centro, lado);

    for (int k = inicio; k < fin;) {
        int o;
        int corte = siguiente_corte(claves, k, fin, nivel, &o);
        double centro_hijo[3];
        centro_del_hijo(centro, lado, o, centro_hijo);
        if (corte - k > UMBRAL_SUBARBOL && nivel + 1 < a->max_profundidad) {
            int hijo = construir_tope(a, claves, k, corte, nivel + 1, centro_hijo, lado / 2.0, pendientes);
            if (hijo < 0) return -1;
            a->hijos[8 * id + o] = hijo;
        } else {
            Subarbol s = {0};
            s.inicio = k;
            s.fin = corte;
            s.nivel = nivel + 1;
            for (int c = 0; c < 3; c++) s.centro[c] = centro_hijo[c];
            s.lado = lado / 2.0;
            s.padre = id;
            s.octante = o; /* el enlace padre -> hijo se pone al final */
            if (agregar_subarbol(pendientes, s) != 0) return -1;
        }
        k = corte;
    }
    return id;
}

/* Fase 2: cuántos nodos tendrá el subárbol de [inicio, fin). Es la misma
 * partición que construir_nodo, pero sin escribir nada: solo cuenta. */
static int contar_nodos(const uint64_t *claves, int inicio, int fin, int nivel, int max_profundidad) {
    if (fin - inicio <= 1 || nivel >= max_profundidad) return 1; /* hoja */
    int total = 1;
    for (int k = inicio; k < fin;) {
        int o;
        int corte = siguiente_corte(claves, k, fin, nivel, &o);
        total += contar_nodos(claves, k, corte, nivel + 1, max_profundidad);
        k = corte;
    }
    return total;
}

/* Fase 5: masa y centro de masa de los nodos de arriba (números < num_tope),
 * de abajo hacia arriba. Los subárboles ya traen los suyos. */
static void completar_masas(Octree *a, int id, int num_tope) {
    for (int o = 0; o < 8; o++) {
        int h = a->hijos[8 * id + o];
        if (h != -1 && h < num_tope) completar_masas(a, h, num_tope);
    }
    masa_desde_hijos(a, id);
}

int construir_octree_paralelo(Octree *a, const Particulas *p, const uint64_t *claves, Caja caja,
                              int max_profundidad) {
    /* Pocas partículas: no vale la pena repartir */
    if (p->n <= UMBRAL_SUBARBOL) return construir_octree_recursivo(a, p, claves, caja, max_profundidad);

    double centro_raiz[3];
    for (int c = 0; c < 3; c++) centro_raiz[c] = caja.origen[c] + caja.lado / 2.0;

    /* ---- Fase 1 (secuencial): árbol de arriba y lista de subárboles ---- */
    ListaSubarboles lista = {0};
    int error = reservar_octree(a, 1024, max_profundidad) != 0 ||
                construir_tope(a, claves, 0, p->n, 0, centro_raiz, caja.lado, &lista) < 0;
    int num_tope = a->num_nodos;

    /* ---- Fase 2 (paralela): cada task cuenta los nodos de un subárbol ----
     * Un hilo (single) recorre la lista y crea una task por subárbol; los
     * demás hilos las toman a medida que quedan libres (balance de carga).
     * La barrera al final de la región paralela espera a todas las tasks. */
    if (!error) {
#pragma omp parallel
#pragma omp single
        for (int s = 0; s < lista.n; s++) {
#pragma omp task firstprivate(s) shared(lista)
            lista.v[s].num_nodos =
                contar_nodos(claves, lista.v[s].inicio, lista.v[s].fin, lista.v[s].nivel, max_profundidad);
        }
    }

    /* ---- Fase 3 (secuencial): suma de prefijos ----
     * Cada subárbol recibe un rango de números propio: empieza donde termina
     * el anterior. Con el total, los arreglos se reservan UNA sola vez. */
    if (!error) {
        int total = num_tope;
        for (int s = 0; s < lista.n; s++) {
            lista.v[s].desplazamiento = total;
            total += lista.v[s].num_nodos;
        }
        error = cambiar_capacidad(a, total) != 0;
        if (!error) a->num_nodos = total;
    }

    /* ---- Fase 4 (paralela): cada task construye su subárbol EN SU RANGO ----
     * Los rangos no se tocan entre sí y la capacidad ya alcanza (nuevo_nodo
     * no agranda nada): no hay carreras y no hacen falta candados. */
    if (!error) {
#pragma omp parallel
#pragma omp single
        for (int s = 0; s < lista.n; s++) {
#pragma omp task firstprivate(s) shared(lista)
            {
                Subarbol *sa = &lista.v[s];
                int siguiente = sa->desplazamiento;
                construir_nodo(a, p, claves, sa->inicio, sa->fin, sa->nivel, sa->centro, sa->lado, &siguiente);
            }
        }
        /* enlaces padre -> raíz de cada subárbol */
        for (int s = 0; s < lista.n; s++) {
            a->hijos[8 * lista.v[s].padre + lista.v[s].octante] = lista.v[s].desplazamiento;
        }
        /* ---- Fase 5 (secuencial): masas de los nodos de arriba ---- */
        completar_masas(a, 0, num_tope);
    }

    free(lista.v);
    if (error) {
        fprintf(stderr, "error: sin memoria construyendo el octree\n");
        liberar_octree(a);
        return -1;
    }
    return 0;
}

int construir_octree(Octree *a, const Particulas *p, const uint64_t *claves, Caja caja, int max_profundidad) {
    if (max_profundidad < 1 || max_profundidad > MORTON_NIVELES) {
        fprintf(stderr, "error: la profundidad máxima debe estar entre 1 y %d\n", MORTON_NIVELES);
        return -1;
    }
#ifdef _OPENMP
    return construir_octree_paralelo(a, p, claves, caja, max_profundidad);
#else
    /* Versión secuencial: la construcción más rápida en un solo hilo (sin el
     * trabajo extra de contar), que es la base honesta para el speedup. */
    return construir_octree_recursivo(a, p, claves, caja, max_profundidad);
#endif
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
