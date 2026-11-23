#include "particulas.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int reservar_particulas(Particulas *p, int n) {
    p->n = n;
    p->pos = malloc(sizeof(double) * 3 * (size_t)n);
    p->vel = malloc(sizeof(double) * 3 * (size_t)n);
    p->masa = malloc(sizeof(double) * (size_t)n);
    if (!p->pos || !p->vel || !p->masa) {
        fprintf(stderr, "error: sin memoria para %d partículas\n", n);
        liberar_particulas(p);
        return -1;
    }
    return 0;
}

void liberar_particulas(Particulas *p) {
    free(p->pos);
    free(p->vel);
    free(p->masa);
    p->pos = p->vel = p->masa = NULL;
    p->n = 0;
}

int leer_particulas(const char *ruta, Particulas *p) {
    FILE *f = fopen(ruta, "r");
    if (!f) {
        perror(ruta);
        return -1;
    }

    /* No sabemos N de antemano: se empieza con espacio para 1024 partículas
     * y se duplica cada vez que se llena. */
    int capacidad = 1024;
    if (reservar_particulas(p, capacidad) != 0) {
        fclose(f);
        return -1;
    }

    int n = 0;
    double x, y, z, vx, vy, vz, m;
    int leidos;
    while ((leidos = fscanf(f, "%lf %lf %lf %lf %lf %lf %lf", &x, &y, &z, &vx, &vy, &vz, &m)) == 7) {
        if (n == capacidad) {
            capacidad *= 2;
            double *pos = realloc(p->pos, sizeof(double) * 3 * (size_t)capacidad);
            double *vel = realloc(p->vel, sizeof(double) * 3 * (size_t)capacidad);
            double *masa = realloc(p->masa, sizeof(double) * (size_t)capacidad);
            if (pos) p->pos = pos;
            if (vel) p->vel = vel;
            if (masa) p->masa = masa;
            if (!pos || !vel || !masa) {
                fprintf(stderr, "error: sin memoria leyendo %s\n", ruta);
                liberar_particulas(p);
                fclose(f);
                return -1;
            }
        }
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(vx) || !isfinite(vy) || !isfinite(vz) ||
            !(m > 0.0)) {
            fprintf(stderr, "error: fila %d de %s tiene valores no finitos o masa no positiva\n", n + 1, ruta);
            liberar_particulas(p);
            fclose(f);
            return -1;
        }
        p->pos[3 * n + 0] = x;
        p->pos[3 * n + 1] = y;
        p->pos[3 * n + 2] = z;
        p->vel[3 * n + 0] = vx;
        p->vel[3 * n + 1] = vy;
        p->vel[3 * n + 2] = vz;
        p->masa[n] = m;
        n++;
    }

    if (leidos != EOF) {
        fprintf(stderr, "error: la fila %d de %s no tiene 7 números\n", n + 1, ruta);
        liberar_particulas(p);
        fclose(f);
        return -1;
    }
    fclose(f);

    if (n == 0) {
        fprintf(stderr, "error: %s no tiene partículas\n", ruta);
        liberar_particulas(p);
        return -1;
    }
    p->n = n;
    return 0;
}

int escribir_aceleraciones(const char *ruta, const double *acc, int n) {
    FILE *f = fopen(ruta, "w");
    if (!f) {
        perror(ruta);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        fprintf(f, "%.17g %.17g %.17g\n", acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]);
    }
    fclose(f);
    return 0;
}

int escribir_particulas(const char *ruta, const Particulas *p, const int *orden) {
    /* fila[r] = posición k de la partícula que va en la fila r */
    int *fila = malloc(sizeof(int) * (size_t)p->n);
    if (!fila) {
        fprintf(stderr, "error: sin memoria\n");
        return -1;
    }
    for (int k = 0; k < p->n; k++) fila[orden ? orden[k] : k] = k;

    FILE *f = fopen(ruta, "w");
    if (!f) {
        perror(ruta);
        free(fila);
        return -1;
    }
    for (int r = 0; r < p->n; r++) {
        int k = fila[r];
        const double *x = &p->pos[3 * k], *v = &p->vel[3 * k];
        fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", x[0], x[1], x[2], v[0], v[1], v[2], p->masa[k]);
    }
    fclose(f);
    free(fila);
    return 0;
}
