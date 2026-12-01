#include "parametros.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void uso(const char *programa) {
    fprintf(stderr,
            "uso: %s ARCHIVO_PARTICULAS [opciones]\n"
            "  --theta T     criterio de apertura (defecto 0.5)\n"
            "  --eps E       suavizado gravitacional (defecto 0.01)\n"
            "  --dt D        paso de tiempo (defecto 0.001)\n"
            "  --pasos P     pasos de leapfrog; 0 = solo fuerzas (defecto 0)\n"
            "  --hilos H     número de hilos (defecto 1)\n"
            "  --schedule S  reparto de fuerzas en OpenMP: static, dynamic o guided (defecto dynamic)\n"
            "  --chunk C     bloque del reparto de fuerzas (defecto 64)\n"
            "  --prof-max P  profundidad máxima del octree, 1..21 (defecto 21)\n"
            "  --salida A    escribe las aceleraciones iniciales en A (N x 3)\n"
            "  --final A     escribe el estado final en A (N x 7, orden del archivo)\n"
            "  --energia K   mide la energía (exacta, O(N^2)) cada K pasos; 0 = no\n"
            "  --bloque B    hilos por bloque en CUDA, 32..1024 (defecto 256)\n",
            programa);
}

void leer_parametros(int argc, char **argv, Parametros *p) {
    p->entrada = NULL;
    p->salida = NULL;
    p->final = NULL;
    p->theta = 0.5;
    p->eps = 0.01;
    p->dt = 0.001;
    p->pasos = 0;
    p->hilos = 1;
    p->chunk = 64;
    p->schedule = "dynamic";
    p->prof_max = 21;
    p->energia = 0;
    p->bloque = 256;

    static struct option opciones[] = {
        {"theta", required_argument, 0, 't'}, {"eps", required_argument, 0, 'e'},
        {"dt", required_argument, 0, 'd'},    {"pasos", required_argument, 0, 'p'},
        {"hilos", required_argument, 0, 'h'}, {"chunk", required_argument, 0, 'c'},
        {"salida", required_argument, 0, 's'}, {"prof-max", required_argument, 0, 'm'},
        {"final", required_argument, 0, 'f'}, {"energia", required_argument, 0, 'g'},
        {"schedule", required_argument, 0, 'r'}, {"bloque", required_argument, 0, 'b'},
        {"ayuda", no_argument, 0, 'a'},
        {0, 0, 0, 0}};

    int op;
    while ((op = getopt_long(argc, argv, "", opciones, NULL)) != -1) {
        switch (op) {
            case 't': p->theta = atof(optarg); break;
            case 'e': p->eps = atof(optarg); break;
            case 'd': p->dt = atof(optarg); break;
            case 'p': p->pasos = atoi(optarg); break;
            case 'h': p->hilos = atoi(optarg); break;
            case 'c': p->chunk = atoi(optarg); break;
            case 's': p->salida = optarg; break;
            case 'm': p->prof_max = atoi(optarg); break;
            case 'f': p->final = optarg; break;
            case 'g': p->energia = atoi(optarg); break;
            case 'r': p->schedule = optarg; break;
            case 'b': p->bloque = atoi(optarg); break;
            default: uso(argv[0]); exit(op == 'a' ? 0 : 1);
        }
    }

    if (optind != argc - 1) {
        uso(argv[0]);
        exit(1);
    }
    p->entrada = argv[optind];

    int schedule_valido = strcmp(p->schedule, "static") == 0 || strcmp(p->schedule, "dynamic") == 0 ||
                          strcmp(p->schedule, "guided") == 0;
    if (p->theta < 0 || p->eps < 0 || p->dt <= 0 || p->pasos < 0 || p->hilos < 1 || p->chunk < 1 || p->prof_max < 1 ||
        p->prof_max > 21 || p->energia < 0 || p->bloque < 32 || p->bloque > 1024 || !schedule_valido) {
        fprintf(stderr, "error: parámetros fuera de rango\n");
        exit(1);
    }
}

void imprimir_parametros(const Parametros *p) {
    printf("entrada=%s theta=%g eps=%g dt=%g pasos=%d hilos=%d schedule=%s chunk=%d prof_max=%d energia=%d\n",
           p->entrada, p->theta, p->eps, p->dt, p->pasos, p->hilos, p->schedule, p->chunk, p->prof_max, p->energia);
}
