"""
Fuerzas de Barnes-Hut repartidas entre PROCESOS (multiprocessing).

Por qué procesos y no hilos: en CPython el GIL deja ejecutar código Python a
un solo hilo a la vez. Cada proceso tiene su propio intérprete, así que P
procesos sí usan P núcleos. A cambio, los procesos NO comparten memoria: el
árbol hay que hacérselo llegar a cada uno. El enunciado pide comparar cómo:

  "compartida"  El proceso principal construye el árbol y lo copia a bloques
                de multiprocessing.shared_memory. Los trabajadores crean
                arreglos NumPy encima de esos bloques: leen el mismo árbol
                sin copiarlo. Las aceleraciones también se escriben en un
                bloque compartido (cada proceso en sus filas: sin carreras).
  "local"       Se comparten solo las partículas ordenadas y sus claves;
                cada trabajador reconstruye el árbol completo por su cuenta
                (trabajo repetido P veces, pero sin copiar el árbol).
  "pipe"        El árbol y las partículas se serializan (pickle) y se envían
                por un Pipe a cada trabajador; las aceleraciones vuelven por
                el mismo Pipe. Es la comunicación por mensajes.

Reparto del trabajo (en unidades de grupos del recorrido, ver fuerzas.py):

  "dinamico"  Un contador compartido (multiprocessing.Value) dice cuál es el
              siguiente bloque de grupos libre. Cada trabajador toma el
              siguiente al terminar el suyo. Leer y aumentar el contador
              debe ser atómico: se hace con su candado (get_lock); sin él,
              dos procesos podrían tomar el mismo bloque.
  "estatico"  El trabajador w calcula el tramo contiguo w de P tramos iguales.

Los trabajadores se crean UNA vez y atienden todos los pasos: crear un
proceso cuesta decenas de milisegundos (en Windows arranca un intérprete nuevo).
"""

import multiprocessing as mp
import os
import pickle
import sys
import time
from multiprocessing import shared_memory

import numpy as np

from python_mp.fuerzas import GRUPOS_POR_LOTE, TAM_GRUPO, calcular_aceleraciones
from python_mp.octree import Octree, construir_octree

ESTRATEGIAS = ("compartida", "local", "pipe")
REPARTOS = ("dinamico", "estatico")
CAMPOS_ARBOL = ("hijos", "inicio", "fin", "masa", "com", "centro", "lado", "es_hoja")
BLOQUE_GRUPOS = 16  # grupos por bloque en el reparto dinámico


# ---------------------------------------------------------------------------
# Memoria compartida
# ---------------------------------------------------------------------------

class BloquesPublicados:
    """Lado del proceso principal: un bloque de shared_memory por arreglo.

    El árbol cambia de tamaño en cada paso; un bloque se reutiliza mientras
    alcance y solo se crea uno nuevo (25 % más grande) cuando no."""

    def __init__(self):
        self.bloques = {}

    def _bloque(self, campo, nbytes):
        shm = self.bloques.get(campo)
        if shm is None or shm.size < nbytes:
            if shm is not None:
                shm.close()
                shm.unlink()
            shm = shared_memory.SharedMemory(create=True, size=max(int(nbytes * 1.25), 1))
            self.bloques[campo] = shm
        return shm

    def reservar(self, campo, forma, tipo):
        """Arreglo vacío en memoria compartida: (descriptor, vista)."""
        tipo = np.dtype(tipo)
        nbytes = int(np.prod(forma)) * tipo.itemsize
        shm = self._bloque(campo, nbytes)
        vista = np.ndarray(forma, tipo, buffer=shm.buf)
        return (shm.name, tuple(forma), tipo.str), vista

    def publicar(self, campo, arreglo):
        """Copia un arreglo a memoria compartida y devuelve su descriptor."""
        descriptor, vista = self.reservar(campo, arreglo.shape, arreglo.dtype)
        vista[...] = arreglo
        return descriptor

    def cerrar(self):
        for shm in self.bloques.values():
            shm.close()
            shm.unlink()
        self.bloques = {}


class BloquesAbiertos:
    """Lado del trabajador: abre los bloques por nombre y crea vistas NumPy."""

    def __init__(self):
        self.abiertos = {}

    def vista(self, descriptor):
        nombre, forma, tipo = descriptor
        shm = self.abiertos.get(nombre)
        if shm is None:
            # En Linux, el "resource tracker" anota cada bloque abierto para
            # borrarlo cuando el proceso termine. Pero el dueño del bloque es el
            # proceso principal: el trabajador solo lo usa. Además, todos los
            # procesos comparten el mismo tracker, así que si el trabajador
            # quita la anotación, el principal ya no la encuentra al hacer
            # unlink() e imprime "KeyError: '/psm_...'".
            # Desde Python 3.13, track=False abre el bloque sin anotarlo.
            # En Windows no hay tracker: el sistema borra el bloque cuando
            # ningún proceso lo tiene abierto.
            if sys.version_info >= (3, 13):
                shm = shared_memory.SharedMemory(name=nombre, track=False)
            else:
                shm = shared_memory.SharedMemory(name=nombre)
                if os.name != "nt":
                    from multiprocessing import resource_tracker
                    resource_tracker.unregister(shm._name, "shared_memory")
            self.abiertos[nombre] = shm
        return np.ndarray(forma, np.dtype(tipo), buffer=shm.buf)

    def soltar_excepto(self, nombres):
        """Cierra los bloques que ya no se usan (el principal creó otros más grandes)."""
        for nombre in list(self.abiertos):
            if nombre not in nombres:
                self.abiertos.pop(nombre).close()


# ---------------------------------------------------------------------------
# Trabajador
# ---------------------------------------------------------------------------

def tomar_bloque(contador, bloque):
    """Reparto dinámico: devuelve el primer grupo del siguiente bloque libre."""
    with contador.get_lock():  # leer y aumentar como una sola operación
        g = contador.value
        contador.value = g + bloque
    return g


def rangos_de_grupos(w, procesos, total, reparto, bloque, contador):
    """Rangos [g0, g1) que calcula el trabajador w."""
    if reparto == "estatico":
        g0, g1 = w * total // procesos, (w + 1) * total // procesos
        if g1 > g0:
            yield g0, g1
        return
    while True:
        g0 = tomar_bloque(contador, bloque)
        if g0 >= total:
            return
        yield g0, min(g0 + bloque, total)


def trabajador(w, procesos, conexion, contador):
    bloques = BloquesAbiertos()
    conexion.send("listo")  # ya importó NumPy y los módulos: puede recibir órdenes
    while True:
        orden = conexion.recv()
        if orden is None:
            break
        t0 = time.perf_counter()
        estrategia = orden["estrategia"]
        tam_grupo = orden["tam_grupo"]
        piezas = []

        # 1. Conseguir el árbol según la estrategia
        if estrategia == "pipe":
            arbol, pos, masa = pickle.loads(conexion.recv_bytes())
        else:
            bloques.soltar_excepto({d[0] for d in orden["bloques"].values()})
            v = {campo: bloques.vista(d) for campo, d in orden["bloques"].items()}
            pos, masa = v["pos"], v["masa"]
            if estrategia == "compartida":
                arbol = Octree(**{c: v["arbol_" + c] for c in CAMPOS_ARBOL}, profundidad=-1)
            else:  # local: cada trabajador construye su propio árbol
                origen, lado, prof_max = orden["caja"]
                arbol = construir_octree(pos, masa, v["claves"], origen, lado, prof_max)
            acc_salida, inter_salida = v["acc"], v["inter"]
        t1 = time.perf_counter()

        # 2. Calcular los grupos que le tocan
        n = len(masa)
        total = (n + tam_grupo - 1) // tam_grupo
        num_grupos = 0
        for g0, g1 in rangos_de_grupos(w, procesos, total, orden["reparto"], orden["bloque"], contador):
            acc, inter = calcular_aceleraciones(arbol, pos, masa, orden["theta"], orden["eps"],
                                                tam_grupo, orden["lote"], g0, g1)
            i0 = g0 * tam_grupo
            if estrategia == "pipe":
                piezas.append((i0, acc, inter))
            else:
                # Cada bloque de grupos son filas distintas: sin carreras
                acc_salida[i0:i0 + len(acc)] = acc
                inter_salida[i0:i0 + len(inter)] = inter
            num_grupos += g1 - g0
        t2 = time.perf_counter()

        # Soltar las vistas antes de la próxima orden (un bloque con vistas
        # vivas no se puede cerrar)
        del arbol, pos, masa
        if estrategia != "pipe":
            del v, acc_salida, inter_salida
        respuesta = {"t_arbol": t1 - t0, "t_calculo": t2 - t1, "grupos": num_grupos}
        if estrategia == "pipe":
            conexion.send(respuesta)
            conexion.send_bytes(pickle.dumps(piezas, protocol=pickle.HIGHEST_PROTOCOL))
        else:
            conexion.send(respuesta)
    for shm in bloques.abiertos.values():
        shm.close()


# ---------------------------------------------------------------------------
# Proceso principal
# ---------------------------------------------------------------------------

class ProcesosBH:
    """Conjunto de trabajadores. Se usa como la función `evaluar` de
    simulacion.calcular_fuerzas:  acc, inter = procesos(arbol, pos, masa, theta, eps)."""

    def __init__(self, procesos, estrategia="compartida", reparto="dinamico", bloque=BLOQUE_GRUPOS,
                 tam_grupo=TAM_GRUPO, lote=GRUPOS_POR_LOTE):
        if estrategia not in ESTRATEGIAS or reparto not in REPARTOS or procesos < 1:
            raise ValueError("estrategia, reparto o número de procesos inválido")
        self.procesos = procesos
        self.estrategia = estrategia
        self.reparto = reparto
        self.bloque = bloque
        self.tam_grupo = tam_grupo
        self.lote = lote
        # Con "local" el árbol lo construye cada trabajador, no el principal
        self.construye_arbol = estrategia == "local"
        self.ultimos_tiempos = {}
        self.publicados = BloquesPublicados()

        # Cada trabajador importa NumPy, y su biblioteca BLAS (OpenBLAS) reserva memoria
        # para un hilo por CPU lógica. Con muchos procesos eso agota la memoria virtual
        # de Windows (falló con 48). Las fuerzas no usan BLAS: un hilo basta. Los hijos
        # heredan esta variable; setdefault respeta un valor que ya venga de afuera.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        ctx = mp.get_context("spawn")  # igual en Windows y Linux
        self.contador = ctx.Value("q", 0)
        self.conexiones, self.trabajadores = [], []
        for w in range(procesos):
            principal, hijo = ctx.Pipe()
            p = ctx.Process(target=trabajador, args=(w, procesos, hijo, self.contador), daemon=True)
            p.start()
            self.conexiones.append(principal)
            self.trabajadores.append(p)
        # Esperar el arranque de todos, para que no se cuente en el primer paso
        for c in self.conexiones:
            if c.recv() != "listo":
                raise RuntimeError("un trabajador no arrancó")

    def __call__(self, arbol, pos, masa, theta, eps, datos_arbol=None):
        n = len(masa)
        t0 = time.perf_counter()
        self.contador.value = 0
        orden = {"estrategia": self.estrategia, "reparto": self.reparto, "bloque": self.bloque,
                 "tam_grupo": self.tam_grupo, "lote": self.lote, "theta": theta, "eps": eps}

        if self.estrategia == "pipe":
            datos = pickle.dumps((arbol, pos, masa), protocol=pickle.HIGHEST_PROTOCOL)  # una vez
            for c in self.conexiones:
                c.send(orden)
                c.send_bytes(datos)
        else:
            d = {"pos": self.publicados.publicar("pos", pos), "masa": self.publicados.publicar("masa", masa)}
            if self.estrategia == "compartida":
                for campo in CAMPOS_ARBOL:  # "arbol_masa" no se confunde con la masa de las partículas
                    d["arbol_" + campo] = self.publicados.publicar("arbol_" + campo, getattr(arbol, campo))
            else:
                claves, origen, lado, prof_max = datos_arbol
                d["claves"] = self.publicados.publicar("claves", claves)
                orden["caja"] = (origen, lado, prof_max)
            d["acc"], acc_compartida = self.publicados.reservar("acc", (n, 3), np.float64)
            d["inter"], inter_compartida = self.publicados.reservar("inter", (n,), np.int64)
            orden["bloques"] = d
            for c in self.conexiones:
                c.send(orden)
        t1 = time.perf_counter()

        # Esperar a todos (cada uno avisa al terminar)
        respuestas = []
        if self.estrategia == "pipe":
            acc = np.empty((n, 3))
            inter = np.empty(n, dtype=np.int64)
            for c in self.conexiones:
                respuestas.append(c.recv())
                for i0, a, k in pickle.loads(c.recv_bytes()):
                    acc[i0:i0 + len(a)] = a
                    inter[i0:i0 + len(k)] = k
        else:
            respuestas = [c.recv() for c in self.conexiones]
            acc = acc_compartida.copy()  # el bloque se reutiliza en el próximo paso
            inter = inter_compartida.copy()
            del acc_compartida, inter_compartida
        t2 = time.perf_counter()

        if sum(r["grupos"] for r in respuestas) != (n + self.tam_grupo - 1) // self.tam_grupo:
            raise RuntimeError("no se calcularon todos los grupos")
        calculo = [r["t_calculo"] for r in respuestas]
        self.ultimos_tiempos = {
            "enviar o publicar": t1 - t0,
            "arbol en trabajadores (max)": max(r["t_arbol"] for r in respuestas),
            "calculo por trabajador (max)": max(calculo),
            "calculo por trabajador (min)": min(calculo),
            "espera y recogida": t2 - t1,
        }
        return acc, inter

    def cerrar(self):
        for c in self.conexiones:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self.trabajadores:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.publicados.cerrar()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cerrar()
