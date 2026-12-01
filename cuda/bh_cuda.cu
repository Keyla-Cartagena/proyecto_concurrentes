/*
 * Barnes-Hut en CUDA.
 *
 * Todo el paso ocurre en la GPU; la CPU solo lee el archivo, lanza los
 * kernels y escribe los resultados. Fases de cada evaluación de fuerzas:
 *
 *   1. ORDEN   caja global (thrust::transform_reduce), clave Morton de cada
 *              partícula (un hilo por partícula) y thrust::sort_by_key, que
 *              devuelve la permutación; con ella se reordenan las partículas.
 *   2. ÁRBOL   octree plano, construido NIVEL POR NIVEL como en la versión
 *              Python: en el nivel L, una celda empieza donde cambian los
 *              primeros 3·L bits de la clave. Cada nivel son dos kernels y una
 *              suma de prefijos (thrust::inclusive_scan). Luego masa y centro
 *              de masa, de abajo hacia arriba, un kernel por nivel.
 *   3. FUERZAS un hilo por partícula, en ORDEN MORTON: los hilos de un warp
 *              (32 seguidos) son partículas vecinas, recorren caminos
 *              parecidos del árbol y divergen poco. Pila explícita, sin
 *              recursión, igual que c_common/fuerzas.c.
 *   4. MOVER   kick y drift de leapfrog, un hilo por componente.
 *
 * Precisión: posiciones, velocidades y masas en double (la integración
 * acumula error); el árbol y el recorrido en float, que la T4 calcula unas
 * 32 veces más rápido que double. El error de usar float (p99 ~ 3e-6) es
 * mucho menor que el de la aproximación con theta = 0.5 (~1e-2).
 *
 * Cada fase se mide con cudaEvent (tiempo de GPU).
 *
 * Uso:  ./bh_cuda ARCHIVO [--theta T] [--eps E] [--dt D] [--pasos P]
 *                         [--bloque B] [--energia K] [--salida A] [--final A]
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

extern "C" {
#include "morton.h"
#include "parametros.h"
#include "particulas.h"
#include "simulacion.h"
#include "tiempo.h"
}

/* Toda llamada a CUDA se revisa: un error no detectado da resultados basura */
#define REVISAR(llamada)                                                                              \
    do {                                                                                              \
        cudaError_t e_ = (llamada);                                                                   \
        if (e_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "error de CUDA en %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)

#define PILA_GPU 256 /* igual que PILA_MAX en c_common/fuerzas.h */

template <typename T>
static T *P(thrust::device_vector<T> &v) {
    return thrust::raw_pointer_cast(v.data());
}

static int bloques(int n, int hilos) { return (n + hilos - 1) / hilos; }

/* ======================================================================
 * 1. ORDEN: caja global, claves Morton y ordenamiento
 * ====================================================================== */

struct CajaMinMax {
    double minimo[3], maximo[3];
};

/* Para transform_reduce: la "caja" de una sola partícula ... */
struct CajaDeParticula {
    const double *pos;
    __host__ __device__ CajaMinMax operator()(int i) const {
        CajaMinMax c;
        for (int k = 0; k < 3; k++) c.minimo[k] = c.maximo[k] = pos[3 * i + k];
        return c;
    }
};

/* ... y cómo se juntan dos cajas (mínimo de mínimos, máximo de máximos) */
struct UnirCajas {
    __host__ __device__ CajaMinMax operator()(const CajaMinMax &a, const CajaMinMax &b) const {
        CajaMinMax c;
        for (int k = 0; k < 3; k++) {
            c.minimo[k] = a.minimo[k] < b.minimo[k] ? a.minimo[k] : b.minimo[k];
            c.maximo[k] = a.maximo[k] > b.maximo[k] ? a.maximo[k] : b.maximo[k];
        }
        return c;
    }
};

/* Las mismas funciones que c_common/morton.c, compiladas para la GPU: dan
 * exactamente las mismas claves que la versión secuencial. */
__device__ uint64_t expandir_bits_gpu(uint32_t v) {
    uint64_t x = v & 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2) & 0x1249249249249249ULL;
    return x;
}

__device__ uint32_t cuantizar_gpu(double valor, double origen, double lado) {
    double t = (valor - origen) / lado;
    double q = t * (double)(1u << MORTON_BITS);
    if (q < 0.0) return 0;
    if (q >= (double)MORTON_MAX) return MORTON_MAX;
    return (uint32_t)q;
}

__global__ void kernel_claves(int n, const double *pos, Caja caja, uint64_t *claves, int *perm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = expandir_bits_gpu(cuantizar_gpu(pos[3 * i + 0], caja.origen[0], caja.lado));
    uint64_t y = expandir_bits_gpu(cuantizar_gpu(pos[3 * i + 1], caja.origen[1], caja.lado));
    uint64_t z = expandir_bits_gpu(cuantizar_gpu(pos[3 * i + 2], caja.origen[2], caja.lado));
    claves[i] = (x << 2) | (y << 1) | z;
    perm[i] = i;
}

/* La partícula que queda en k es la que estaba en perm[k] */
__global__ void kernel_permutar(int n, const int *perm, const double *pos, const double *vel, const double *masa,
                                const int *orden, double *pos2, double *vel2, double *masa2, int *orden2,
                                float *posf, float *masaf) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    int j = perm[k];
    for (int c = 0; c < 3; c++) {
        pos2[3 * k + c] = pos[3 * j + c];
        vel2[3 * k + c] = vel[3 * j + c];
        posf[3 * k + c] = (float)pos[3 * j + c]; /* copia en float para el recorrido */
    }
    masa2[k] = masa[j];
    masaf[k] = (float)masa[j];
    orden2[k] = orden[j];
}

/* ======================================================================
 * 2. ÁRBOL nivel por nivel
 * ====================================================================== */

__device__ uint64_t prefijo(uint64_t clave, int nivel) { return clave >> (3 * (MORTON_NIVELES - nivel)); }

/* Una celda del nivel empieza en la partícula i si i sigue activa (su celda
 * se divide) y su prefijo cambia respecto a la anterior, o la anterior ya no
 * está activa. */
__global__ void kernel_marcar_inicios(int n, const uint64_t *claves, const int *activa, int nivel, int *empieza) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int e = activa[i];
    if (e && i > 0) e = !activa[i - 1] || prefijo(claves[i], nivel) != prefijo(claves[i - 1], nivel);
    empieza[i] = e;
}

/* celda[i] = cuántas celdas empezaron hasta i (suma de prefijos de empieza);
 * la celda de la partícula activa i es la número celda[i] - 1 del nivel, y
 * su nodo es primer + celda[i] - 1. Quien empieza la celda escribe inicio,
 * padre e hijo; quien la termina escribe fin. Nadie escribe lo mismo que otro. */
__global__ void kernel_crear_nodos(int n, const uint64_t *claves, const int *activa, const int *empieza,
                                   const int *celda, const int *nodo_de, int nivel, int primer, int *hijos,
                                   int *inicio, int *fin, float *lado) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !activa[i]) return;
    int id = primer + celda[i] - 1;
    if (empieza[i]) {
        int padre = nodo_de[i];
        int o = (int)(prefijo(claves[i], nivel) & 7u);
        inicio[id] = i;
        lado[id] = lado[padre] * 0.5f;
        hijos[8 * padre + o] = id;
    }
    if (i == n - 1 || !activa[i + 1] || empieza[i + 1]) fin[id] = i + 1;
}

/* Cada partícula activa pasa a su celda nueva; si la celda es hoja (una
 * partícula o profundidad máxima), la partícula deja de estar activa. */
__global__ void kernel_bajar(int n, const int *activa_vieja, const int *celda, int primer, const int *inicio,
                             const int *fin, int nivel, int max_prof, int *nodo_de, int *activa) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !activa_vieja[i]) return;
    int id = primer + celda[i] - 1;
    nodo_de[i] = id;
    int hoja = (fin[id] - inicio[id] <= 1) || (nivel >= max_prof);
    activa[i] = !hoja;
}

/* Masa y centro de masa de los nodos [primer, ultimo) de un nivel. Las hojas
 * suman sus partículas; los demás, sus hijos en orden de octante (los hijos
 * están en el nivel siguiente, que ya se calculó). Se acumula en double. */
__global__ void kernel_masas(int primer, int ultimo, const int *hijos, const int *inicio, const int *fin,
                             const double *pos, const double *masa, float *masa_n, float *com) {
    int id = primer + blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= ultimo) return;
    double m = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
    int tiene_hijos = 0;
    for (int o = 0; o < 8; o++) {
        int h = hijos[8 * id + o];
        if (h == -1) continue;
        tiene_hijos = 1;
        double mh = masa_n[h];
        m += mh;
        cx += mh * com[3 * h + 0];
        cy += mh * com[3 * h + 1];
        cz += mh * com[3 * h + 2];
    }
    if (!tiene_hijos) {
        for (int j = inicio[id]; j < fin[id]; j++) {
            m += masa[j];
            cx += masa[j] * pos[3 * j + 0];
            cy += masa[j] * pos[3 * j + 1];
            cz += masa[j] * pos[3 * j + 2];
        }
    }
    masa_n[id] = (float)m;
    com[3 * id + 0] = (float)(cx / m);
    com[3 * id + 1] = (float)(cy / m);
    com[3 * id + 2] = (float)(cz / m);
}

/* ======================================================================
 * 3. FUERZAS: recorrido con pila explícita, un hilo por partícula
 * ====================================================================== */

__global__ void kernel_fuerzas(int n, const int *hijos, const int *inicio, const int *fin, const float *masa_n,
                               const float *com, const float *lado, const float *posf, const float *masaf,
                               float theta2, float eps2, float *acc, int *costo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rx = posf[3 * i], ry = posf[3 * i + 1], rz = posf[3 * i + 2];
    float ax = 0.f, ay = 0.f, az = 0.f;
    int interacciones = 0;

    int pila[PILA_GPU];
    int tope = 0;
    pila[tope++] = 0;
    while (tope > 0) {
        int nodo = pila[--tope];
        int ini = inicio[nodo], fn = fin[nodo];
        int hoja = 1;
        for (int o = 0; o < 8; o++) hoja &= hijos[8 * nodo + o] == -1;

        if (hoja) {
            for (int j = ini; j < fn; j++) {
                if (j == i) continue;
                float dx = posf[3 * j] - rx, dy = posf[3 * j + 1] - ry, dz = posf[3 * j + 2] - rz;
                float inv = rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
                float f = masaf[j] * inv * inv * inv;
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
                interacciones++;
            }
            continue;
        }
        if (!(ini <= i && i < fn)) { /* la celda no contiene a i: criterio de apertura */
            float dx = com[3 * nodo] - rx, dy = com[3 * nodo + 1] - ry, dz = com[3 * nodo + 2] - rz;
            float d2 = dx * dx + dy * dy + dz * dz;
            float s = lado[nodo];
            if (s * s < theta2 * d2) {
                float inv = rsqrtf(d2 + eps2);
                float f = masa_n[nodo] * inv * inv * inv;
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
                interacciones++;
                continue;
            }
        }
        for (int o = 0; o < 8; o++) {
            int h = hijos[8 * nodo + o];
            if (h != -1 && tope < PILA_GPU) pila[tope++] = h;
        }
    }
    acc[3 * i] = ax;
    acc[3 * i + 1] = ay;
    acc[3 * i + 2] = az;
    costo[i] = interacciones;
}

/* ======================================================================
 * 4. MOVER: kick y drift (un hilo por componente)
 * ====================================================================== */

__global__ void kernel_kick(int m, double *vel, const float *acc, double h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < m) vel[k] += (double)acc[k] * h;
}

__global__ void kernel_drift(int m, double *pos, const double *vel, double h) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < m) pos[k] += vel[k] * h;
}

/* ======================================================================
 * Estado en la GPU y una evaluación completa de fuerzas
 * ====================================================================== */

struct SimulacionGPU {
    int n;
    int bloque;    /* hilos por bloque del recorrido */
    int prof_max;
    /* partículas (en orden Morton después de cada evaluación) */
    thrust::device_vector<double> pos, vel, masa, pos2, vel2, masa2;
    thrust::device_vector<int> orden, orden2, perm;
    thrust::device_vector<uint64_t> claves;
    thrust::device_vector<float> posf, masaf, acc;
    thrust::device_vector<int> costo;
    /* árbol plano: mismo formato que c_common/octree.h, con masa y com en float */
    thrust::device_vector<int> hijos, inicio, fin;
    thrust::device_vector<float> masa_n, com, lado;
    int num_nodos, profundidad;
    /* auxiliares de la construcción */
    thrust::device_vector<int> nodo_de, activa, activa2, empieza, celda;
};

/* Tiempo de GPU de cada fase, con eventos de CUDA */
struct TiemposGPU {
    double orden, arbol, fuerzas, mover; /* segundos acumulados */
};

struct Cronometro {
    cudaEvent_t a, b;
    Cronometro() {
        REVISAR(cudaEventCreate(&a));
        REVISAR(cudaEventCreate(&b));
    }
    ~Cronometro() {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void empezar() { REVISAR(cudaEventRecord(a)); }
    double terminar() { /* segundos desde empezar() */
        REVISAR(cudaEventRecord(b));
        REVISAR(cudaEventSynchronize(b));
        float ms;
        REVISAR(cudaEventElapsedTime(&ms, a, b));
        return ms / 1000.0;
    }
};

static void asegurar_capacidad(SimulacionGPU &s, int nodos) {
    if ((int)s.inicio.size() >= nodos) return;
    int cap = 2 * nodos;
    s.hijos.resize(8 * (size_t)cap);
    s.inicio.resize(cap);
    s.fin.resize(cap);
    s.masa_n.resize(cap);
    s.com.resize(3 * (size_t)cap);
    s.lado.resize(cap);
}

static Caja caja_gpu(SimulacionGPU &s) {
    CajaMinMax inicial;
    for (int k = 0; k < 3; k++) {
        inicial.minimo[k] = 1e300;
        inicial.maximo[k] = -1e300;
    }
    CajaDeParticula f = {P(s.pos)};
    CajaMinMax c = thrust::transform_reduce(thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(s.n), f,
                                            inicial, UnirCajas());
    /* El mismo cubo que calcular_caja (c_common/morton.c) */
    double lado = 0.0;
    for (int k = 0; k < 3; k++)
        if (c.maximo[k] - c.minimo[k] > lado) lado = c.maximo[k] - c.minimo[k];
    if (lado == 0.0) lado = 1.0;
    Caja caja;
    for (int k = 0; k < 3; k++) caja.origen[k] = c.minimo[k];
    caja.lado = lado;
    return caja;
}

static void ordenar(SimulacionGPU &s, Caja caja) {
    int n = s.n, hb = 256;
    kernel_claves<<<bloques(n, hb), hb>>>(n, P(s.pos), caja, P(s.claves), P(s.perm));
    REVISAR(cudaGetLastError());
    /* Radix sort de la GPU: ordena las claves y lleva perm con ellas (estable) */
    thrust::sort_by_key(s.claves.begin(), s.claves.end(), s.perm.begin());
    kernel_permutar<<<bloques(n, hb), hb>>>(n, P(s.perm), P(s.pos), P(s.vel), P(s.masa), P(s.orden), P(s.pos2),
                                           P(s.vel2), P(s.masa2), P(s.orden2), P(s.posf), P(s.masaf));
    REVISAR(cudaGetLastError());
    s.pos.swap(s.pos2);
    s.vel.swap(s.vel2);
    s.masa.swap(s.masa2);
    s.orden.swap(s.orden2);
}

static void construir_arbol(SimulacionGPU &s, Caja caja) {
    int n = s.n, hb = 256;
    asegurar_capacidad(s, 2 * n + 64);
    /* Raíz: todas las partículas, el cubo de la caja global */
    thrust::fill(s.hijos.begin(), s.hijos.begin() + 8, -1);
    s.inicio[0] = 0;
    s.fin[0] = n;
    s.lado[0] = (float)caja.lado;
    thrust::fill(s.nodo_de.begin(), s.nodo_de.end(), 0);
    thrust::fill(s.activa.begin(), s.activa.end(), n > 1 ? 1 : 0);

    std::vector<int> primer_id(1, 0); /* primer nodo de cada nivel */
    int total = 1;
    for (int nivel = 1; nivel <= s.prof_max; nivel++) {
        kernel_marcar_inicios<<<bloques(n, hb), hb>>>(n, P(s.claves), P(s.activa), nivel, P(s.empieza));
        REVISAR(cudaGetLastError());
        thrust::inclusive_scan(s.empieza.begin(), s.empieza.end(), s.celda.begin());
        int nuevas = s.celda[n - 1]; /* celdas en este nivel (copia de 4 bytes a la CPU) */
        if (nuevas == 0) break;

        asegurar_capacidad(s, total + nuevas);
        thrust::fill(s.hijos.begin() + 8 * (size_t)total, s.hijos.begin() + 8 * (size_t)(total + nuevas), -1);
        kernel_crear_nodos<<<bloques(n, hb), hb>>>(n, P(s.claves), P(s.activa), P(s.empieza), P(s.celda),
                                                   P(s.nodo_de), nivel, total, P(s.hijos), P(s.inicio), P(s.fin),
                                                   P(s.lado));
        REVISAR(cudaGetLastError());
        /* activa2 = activa antes de bajar (kernel_bajar la lee y escribe activa) */
        thrust::copy(s.activa.begin(), s.activa.end(), s.activa2.begin());
        kernel_bajar<<<bloques(n, hb), hb>>>(n, P(s.activa2), P(s.celda), total, P(s.inicio), P(s.fin), nivel,
                                             s.prof_max, P(s.nodo_de), P(s.activa));
        REVISAR(cudaGetLastError());
        primer_id.push_back(total);
        total += nuevas;
    }
    primer_id.push_back(total);
    s.num_nodos = total;
    s.profundidad = (int)primer_id.size() - 2;

    /* Masas de abajo hacia arriba: un kernel por nivel, del más profundo a la raíz */
    for (int nivel = (int)primer_id.size() - 2; nivel >= 0; nivel--) {
        int primer = primer_id[nivel], ultimo = primer_id[nivel + 1];
        kernel_masas<<<bloques(ultimo - primer, hb), hb>>>(primer, ultimo, P(s.hijos), P(s.inicio), P(s.fin),
                                                           P(s.pos), P(s.masa), P(s.masa_n), P(s.com));
        REVISAR(cudaGetLastError());
    }
}

static void calcular_fuerzas_gpu(SimulacionGPU &s, double theta, double eps, TiemposGPU *t) {
    Cronometro cr;
    cr.empezar();
    Caja caja = caja_gpu(s);
    ordenar(s, caja);
    double t_orden = cr.terminar();

    cr.empezar();
    construir_arbol(s, caja);
    double t_arbol = cr.terminar();

    cr.empezar();
    kernel_fuerzas<<<bloques(s.n, s.bloque), s.bloque>>>(s.n, P(s.hijos), P(s.inicio), P(s.fin), P(s.masa_n),
                                                         P(s.com), P(s.lado), P(s.posf), P(s.masaf),
                                                         (float)(theta * theta), (float)(eps * eps), P(s.acc),
                                                         P(s.costo));
    REVISAR(cudaGetLastError());
    double t_fuerzas = cr.terminar();

    if (t) {
        t->orden += t_orden;
        t->arbol += t_arbol;
        t->fuerzas += t_fuerzas;
    }
}

/* ======================================================================
 * Programa principal
 * ====================================================================== */

static void copiar_a_cpu(SimulacionGPU &s, Particulas *p, std::vector<int> &orden) {
    thrust::copy(s.pos.begin(), s.pos.end(), p->pos);
    thrust::copy(s.vel.begin(), s.vel.end(), p->vel);
    thrust::copy(s.masa.begin(), s.masa.end(), p->masa);
    orden.resize(s.n);
    thrust::copy(s.orden.begin(), s.orden.end(), orden.begin());
}

static void imprimir_energia(const Particulas *p, double eps, int paso, double t, double e0) {
    double k = energia_cinetica(p), u = energia_potencial_directa(p, eps), e = k + u;
    double error = (e0 == 0.0) ? 0.0 : (e - e0) / fabs(e0);
    printf("energia paso %5d  t %.5f  K %.10f  U %.10f  E %.12f  error relativo %+.3e\n", paso, t, k, u, e, error);
}

int main(int argc, char **argv) {
    Parametros par;
    leer_parametros(argc, argv, &par);
    imprimir_parametros(&par);

    cudaDeviceProp prop;
    REVISAR(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, %d SM, %.1f GB, bloque de %d hilos en el recorrido\n", prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9, par.bloque);

    Particulas p;
    double t0 = segundos();
    if (leer_particulas(par.entrada, &p) != 0) return 1;
    double t_lectura = segundos() - t0;
    int n = p.n;

    SimulacionGPU s;
    s.n = n;
    s.bloque = par.bloque;
    s.prof_max = par.prof_max;
    s.pos.assign(p.pos, p.pos + 3 * (size_t)n);
    s.vel.assign(p.vel, p.vel + 3 * (size_t)n);
    s.masa.assign(p.masa, p.masa + n);
    s.pos2.resize(3 * (size_t)n);
    s.vel2.resize(3 * (size_t)n);
    s.masa2.resize(n);
    s.orden.resize(n);
    thrust::sequence(s.orden.begin(), s.orden.end()); /* orden[k] = fila del archivo */
    s.orden2.resize(n);
    s.perm.resize(n);
    s.claves.resize(n);
    s.posf.resize(3 * (size_t)n);
    s.masaf.resize(n);
    s.acc.resize(3 * (size_t)n);
    s.costo.resize(n);
    s.nodo_de.resize(n);
    s.activa.resize(n);
    s.activa2.resize(n);
    s.empieza.resize(n);
    s.celda.resize(n);

    /* Calentamiento: la primera llamada a CUDA y a thrust inicializa el
     * contexto y tarda; no debe contar en los tiempos. */
    {
        TiemposGPU basura = {0, 0, 0, 0};
        calcular_fuerzas_gpu(s, par.theta, par.eps, &basura);
    }

    /* ---- Fuerzas iniciales ---- */
    TiemposGPU inicial = {0, 0, 0, 0};
    calcular_fuerzas_gpu(s, par.theta, par.eps, &inicial);
    long interacciones = thrust::reduce(s.costo.begin(), s.costo.end(), 0L);
    int max_costo = thrust::reduce(s.costo.begin(), s.costo.end(), 0, thrust::maximum<int>());

    printf("N = %d\n", n);
    printf("octree: %d nodos, profundidad %d\n", s.num_nodos, s.profundidad);
    printf("interacciones por partícula: promedio %.1f, máximo %d (suma directa: %d)\n",
           (double)interacciones / n, max_costo, n - 1);
    printf("tiempo lectura: %.4f s\n", t_lectura);
    printf("tiempo claves Morton + ordenamiento: %.4f s\n", inicial.orden);
    printf("tiempo construcción del octree: %.4f s\n", inicial.arbol);
    printf("tiempo recorrido (fuerzas): %.4f s\n", inicial.fuerzas);

    std::vector<int> orden;
    if (par.salida) {
        std::vector<float> acc(3 * (size_t)n);
        thrust::copy(s.acc.begin(), s.acc.end(), acc.begin());
        orden.resize(n);
        thrust::copy(s.orden.begin(), s.orden.end(), orden.begin());
        std::vector<double> acc_original(3 * (size_t)n);
        for (int k = 0; k < n; k++)
            for (int c = 0; c < 3; c++) acc_original[3 * (size_t)orden[k] + c] = acc[3 * (size_t)k + c];
        if (escribir_aceleraciones(par.salida, acc_original.data(), n) != 0) return 1;
        printf("aceleraciones -> %s\n", par.salida);
    }

    /* ---- Integración en el tiempo (leapfrog KDK) ---- */
    if (par.pasos > 0) {
        double e0 = 0.0;
        if (par.energia > 0) {
            copiar_a_cpu(s, &p, orden);
            e0 = energia_cinetica(&p) + energia_potencial_directa(&p, par.eps);
            imprimir_energia(&p, par.eps, 0, 0.0, e0);
        }
        TiemposGPU pasos = {0, 0, 0, 0};
        int m = 3 * n, hb = 256;
        Cronometro cr;
        double t_inicio = segundos();
        for (int k = 1; k <= par.pasos; k++) {
            cr.empezar();
            kernel_kick<<<bloques(m, hb), hb>>>(m, P(s.vel), P(s.acc), 0.5 * par.dt);
            kernel_drift<<<bloques(m, hb), hb>>>(m, P(s.pos), P(s.vel), par.dt);
            REVISAR(cudaGetLastError());
            pasos.mover += cr.terminar();

            calcular_fuerzas_gpu(s, par.theta, par.eps, &pasos);

            cr.empezar();
            kernel_kick<<<bloques(m, hb), hb>>>(m, P(s.vel), P(s.acc), 0.5 * par.dt);
            REVISAR(cudaGetLastError());
            pasos.mover += cr.terminar();

            if (par.energia > 0 && (k % par.energia == 0 || k == par.pasos)) {
                double pausa = segundos();
                copiar_a_cpu(s, &p, orden);
                imprimir_energia(&p, par.eps, k, k * par.dt, e0);
                t_inicio += segundos() - pausa;
            }
        }
        REVISAR(cudaDeviceSynchronize());
        double t_total = segundos() - t_inicio;
        printf("pasos: %d  (dt %g, tiempo simulado %g)\n", par.pasos, par.dt, par.pasos * par.dt);
        printf("tiempo total de los pasos: %.4f s  (%.4f s por paso)\n", t_total, t_total / par.pasos);
        printf("  orden Morton %.4f s | árbol %.4f s | fuerzas %.4f s | kick+drift %.4f s\n", pasos.orden,
               pasos.arbol, pasos.fuerzas, pasos.mover);
    }

    if (par.final) {
        copiar_a_cpu(s, &p, orden);
        if (escribir_particulas(par.final, &p, orden.data()) != 0) return 1;
        printf("estado final -> %s\n", par.final);
    }

    liberar_particulas(&p);
    return 0;
}
