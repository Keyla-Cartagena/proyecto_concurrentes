/*
 * Pruebas de lectura de archivos, caja global, claves Morton y radix sort.
 * Compilar y correr desde secuencial/:  make test
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "morton.h"
#include "particulas.h"

static int fallas = 0;
static int pruebas = 0;

#define VERIFICAR(cond)                                                    \
    do {                                                                   \
        pruebas++;                                                         \
        if (!(cond)) {                                                     \
            fallas++;                                                      \
            fprintf(stderr, "FALLA %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                  \
    } while (0)

static void prueba_expandir_bits(void) {
    VERIFICAR(expandir_bits(0) == 0);
    VERIFICAR(expandir_bits(1) == 1);           /* b0 -> posición 0 */
    VERIFICAR(expandir_bits(2) == 8);           /* b1 -> posición 3 */
    VERIFICAR(expandir_bits(3) == 9);           /* posiciones 0 y 3 */
    VERIFICAR(expandir_bits(0x1fffff) == 0x1249249249249249ULL); /* 21 unos separados */
    VERIFICAR(expandir_bits(0xffffffff) == 0x1249249249249249ULL); /* bits de más se ignoran */
}

static void prueba_clave_y_octantes(void) {
    Caja caja = {{0.0, 0.0, 0.0}, 1.0};

    double origen[3] = {0.0, 0.0, 0.0};
    double esquina[3] = {1.0, 1.0, 1.0};
    VERIFICAR(clave_morton(origen, caja) == 0);
    VERIFICAR(clave_morton(esquina, caja) == 0x7fffffffffffffffULL); /* 63 unos */

    /* x = 0.8 -> mitad alta, y luego cuarto alto     -> bits x: 1, 1
     * y = 0.2 -> mitad baja, y luego cuarto bajo     -> bits y: 0, 0
     * z = 0.6 -> mitad alta, y luego cuarto bajo     -> bits z: 1, 0
     * octante = 4*x + 2*y + z  -> nivel 0: 5, nivel 1: 4 */
    double punto[3] = {0.8, 0.2, 0.6};
    uint64_t k = clave_morton(punto, caja);
    VERIFICAR(octante_en_nivel(k, 0) == 5);
    VERIFICAR(octante_en_nivel(k, 1) == 4);

    /* Los 8 octantes de la raíz */
    for (int o = 0; o < 8; o++) {
        double q[3] = {(o & 4) ? 0.75 : 0.25, (o & 2) ? 0.75 : 0.25, (o & 1) ? 0.75 : 0.25};
        VERIFICAR(octante_en_nivel(clave_morton(q, caja), 0) == o);
    }
}

static double azar(void) { return (double)rand() / ((double)RAND_MAX + 1.0); }

static void prueba_caja(void) {
    int n = 1000;
    double *pos = malloc(sizeof(double) * 3 * n);
    for (int i = 0; i < 3 * n; i++) pos[i] = -2.0 + 5.0 * azar();
    Caja caja = calcular_caja(pos, n);
    int dentro = 1;
    for (int i = 0; i < 3 * n; i++) {
        int c = i % 3;
        if (pos[i] < caja.origen[c] || pos[i] > caja.origen[c] + caja.lado) dentro = 0;
    }
    VERIFICAR(dentro);
    VERIFICAR(caja.lado > 0.0);

    /* Todas las partículas en el mismo punto: lado 1 para no dividir por cero */
    double iguales[6] = {0.3, 0.3, 0.3, 0.3, 0.3, 0.3};
    VERIFICAR(calcular_caja(iguales, 2).lado == 1.0);
    free(pos);
}

/* n puede ser menor que el número de hilos (bloques vacíos en el radix
 * paralelo). rango_completo: claves de 63 bits, para usar los 8 bytes. */
static void prueba_ordenamiento(int n, int rango_completo) {
    uint64_t *claves = malloc(sizeof(uint64_t) * n);
    uint64_t *originales = malloc(sizeof(uint64_t) * n);
    int *indices = malloc(sizeof(int) * n);
    int *visto = calloc(n, sizeof(int));
    for (int i = 0; i < n; i++) {
        /* claves al azar, con repetidas a propósito */
        uint64_t azar = ((uint64_t)rand() << 42) ^ ((uint64_t)rand() << 21) ^ (uint64_t)rand();
        claves[i] = rango_completo ? azar & ((1ULL << 63) - 1) : azar % 5000000ULL;
        if (i % 7 == 0) claves[i] = 42;
        originales[i] = claves[i];
        indices[i] = i;
    }
    VERIFICAR(ordenar_por_clave(claves, indices, n) == 0);

    int ordenado = 1, coincide = 1, permutacion = 1;
    for (int k = 0; k < n; k++) {
        if (k > 0 && claves[k - 1] > claves[k]) ordenado = 0;
        if (originales[indices[k]] != claves[k]) coincide = 0;
        if (indices[k] < 0 || indices[k] >= n || visto[indices[k]]++) permutacion = 0;
    }
    VERIFICAR(ordenado);
    VERIFICAR(coincide);
    VERIFICAR(permutacion);

    /* Estable: entre claves iguales se conserva el orden original */
    int estable = 1;
    for (int k = 1; k < n; k++) {
        if (claves[k - 1] == claves[k] && indices[k - 1] > indices[k]) estable = 0;
    }
    VERIFICAR(estable);

    free(claves);
    free(originales);
    free(indices);
    free(visto);
}

static void prueba_permutar(void) {
    Particulas p;
    reservar_particulas(&p, 5);
    for (int i = 0; i < 5; i++) {
        for (int c = 0; c < 3; c++) {
            p.pos[3 * i + c] = i + 0.1 * c;
            p.vel[3 * i + c] = -i;
        }
        p.masa[i] = 10 + i;
    }
    int indices[5] = {3, 0, 4, 1, 2};
    VERIFICAR(permutar_particulas(&p, indices) == 0);
    int bien = 1;
    for (int k = 0; k < 5; k++) {
        int i = indices[k];
        if (p.masa[k] != 10 + i || p.pos[3 * k + 2] != i + 0.2 || p.vel[3 * k] != -i) bien = 0;
    }
    VERIFICAR(bien);
    liberar_particulas(&p);
}

static void prueba_lectura(void) {
    const char *ruta = "prueba_lectura_tmp.txt";
    FILE *f = fopen(ruta, "w");
    fprintf(f, "0.1 0.2 0.3 0 0 0 0.5\n");
    fprintf(f, "0.27317849149792933 0.5 0.5 0.5 -1e-3 0 0.25\n");
    fprintf(f, "1 1 1 0 0 0 0.25\n");
    fclose(f);

    Particulas p;
    VERIFICAR(leer_particulas(ruta, &p) == 0);
    VERIFICAR(p.n == 3);
    VERIFICAR(p.pos[3] == 0.27317849149792933); /* se lee el double exacto */
    VERIFICAR(p.vel[4] == -1e-3);
    VERIFICAR(p.masa[0] == 0.5);
    liberar_particulas(&p);

    /* Más de 1024 filas: obliga a agrandar los arreglos */
    f = fopen(ruta, "w");
    for (int i = 0; i < 3000; i++) fprintf(f, "%d 0 0 0 0 0 1\n", i);
    fclose(f);
    VERIFICAR(leer_particulas(ruta, &p) == 0);
    VERIFICAR(p.n == 3000);
    VERIFICAR(p.pos[3 * 2999] == 2999.0);
    liberar_particulas(&p);

    /* Fila incompleta y masa negativa: deben fallar */
    f = fopen(ruta, "w");
    fprintf(f, "0 0 0 0 0 0 1\n0 0 0 0 0 0\n");
    fclose(f);
    VERIFICAR(leer_particulas(ruta, &p) == -1);
    f = fopen(ruta, "w");
    fprintf(f, "0 0 0 0 0 0 -1\n");
    fclose(f);
    VERIFICAR(leer_particulas(ruta, &p) == -1);

    remove(ruta);
}

int main(void) {
    srand(42);
    prueba_expandir_bits();
    prueba_clave_y_octantes();
    prueba_caja();
    prueba_ordenamiento(20000, 0);
    prueba_ordenamiento(20000, 1);
    prueba_ordenamiento(1001, 1);
    prueba_ordenamiento(3, 1); /* menos claves que hilos */
    prueba_ordenamiento(1, 1);
    prueba_permutar();
    prueba_lectura();

    if (fallas == 0) {
        printf("OK: %d verificaciones pasaron\n", pruebas);
        return 0;
    }
    printf("%d de %d verificaciones fallaron\n", fallas, pruebas);
    return 1;
}
