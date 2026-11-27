"""
Octree en arreglos planos con NumPy: el MISMO formato que c_common/octree.h.

    hijos[nodo, o]   número del hijo en el octante o (0..7), o -1 si no hay
    inicio, fin      tramo [inicio, fin) de partículas (en orden Morton)
    masa, com[3]     masa total y centro de masa
    centro[3], lado  cubo de la celda

Construcción NIVEL POR NIVEL (en C es recursiva). En Python un ciclo por nodo
sería lento (unos 300 000 nodos con N = 200 000), así que cada nivel se
procesa con operaciones sobre arreglos completos:

    Con las partículas ordenadas por Morton, las celdas del nivel L son los
    tramos donde los primeros 3·L bits de la clave son iguales. Una celda nueva
    empieza donde ese prefijo cambia: una comparación de vectores por nivel.

Una celda con 1 partícula, o en la profundidad máxima, es hoja y no se sigue
partiendo. Los nodos quedan numerados por niveles (raíz = 0, luego todo el
nivel 1, ...), y dentro de cada nivel en orden Morton, así que los hijos de
cada nodo están en orden de octante, igual que en C.

Masa y centro de masa se calculan después, de abajo hacia arriba, sumando en
el mismo orden que C (partículas en orden, hijos en orden de octante), así que
los valores salen iguales bit a bit.
"""

from dataclasses import dataclass

import numpy as np

from python_mp.morton import MORTON_NIVELES


@dataclass
class Octree:
    hijos: np.ndarray   # (num_nodos, 8) int32, -1 = octante vacío
    inicio: np.ndarray  # (num_nodos,) int32
    fin: np.ndarray     # (num_nodos,) int32
    masa: np.ndarray    # (num_nodos,) float64
    com: np.ndarray     # (num_nodos, 3) float64
    centro: np.ndarray  # (num_nodos, 3) float64
    lado: np.ndarray    # (num_nodos,) float64
    es_hoja: np.ndarray  # (num_nodos,) bool, sin hijos
    profundidad: int    # nivel de la hoja más profunda (raíz = 0)

    @property
    def num_nodos(self):
        return len(self.masa)


def construir_octree(pos, masa, claves, origen, lado_caja, max_profundidad=MORTON_NIVELES):
    """Construye el árbol a partir de partículas YA ORDENADAS por clave Morton."""
    if not 1 <= max_profundidad <= MORTON_NIVELES:
        raise ValueError(f"la profundidad máxima debe estar entre 1 y {MORTON_NIVELES}")
    n = len(masa)

    # Datos de cada nivel (una entrada por nivel, cada una un arreglo)
    niv_inicio = [np.array([0])]
    niv_fin = [np.array([n])]
    niv_padre = [np.array([-1])]
    niv_octante = [np.array([-1])]
    niv_centro = [(origen + lado_caja / 2.0)[None, :]]
    niv_lado = [np.array([lado_caja])]
    primer_id = [0]  # número del primer nodo de cada nivel
    total = 1

    # nodo_de[i] = nodo (del último nivel procesado) que contiene a la partícula i.
    # Al terminar es la HOJA de cada partícula.
    nodo_de = np.zeros(n, dtype=np.int64)
    # activa[i] = la celda de la partícula i todavía se divide
    activa = np.full(n, n > 1)

    for nivel in range(1, max_profundidad + 1):
        if not activa.any():
            break
        prefijo = claves >> np.uint64(3 * (MORTON_NIVELES - nivel))

        # Una celda nueva empieza en una partícula activa cuyo prefijo cambia
        # respecto a la anterior (o cuya anterior no está activa).
        empieza = activa.copy()
        empieza[1:] &= ~activa[:-1] | (prefijo[1:] != prefijo[:-1])
        inicios = np.flatnonzero(empieza)
        # ... y termina donde empieza otra o donde se acaban las activas
        cortes = np.append(np.flatnonzero(empieza | ~activa), n)
        fines = cortes[np.searchsorted(cortes, inicios, side="right")]
        largos = fines - inicios

        ids = total + np.arange(len(inicios))
        padres = nodo_de[inicios]  # nodo del nivel anterior que los contiene
        octantes = (prefijo[inicios] & np.uint64(7)).astype(np.int64)

        # Geometría: el hijo está un cuarto de lado del centro del padre
        local = padres - primer_id[nivel - 1]
        centro_padre = niv_centro[nivel - 1][local]
        lado_padre = niv_lado[nivel - 1][local]
        signos = np.stack([np.where(octantes & 4, 0.25, -0.25),
                           np.where(octantes & 2, 0.25, -0.25),
                           np.where(octantes & 1, 0.25, -0.25)], axis=1)
        niv_centro.append(centro_padre + signos * lado_padre[:, None])
        niv_lado.append(lado_padre / 2.0)
        niv_inicio.append(inicios)
        niv_fin.append(fines)
        niv_padre.append(padres)
        niv_octante.append(octantes)
        primer_id.append(total)
        total += len(inicios)

        # Las partículas pasan a su celda nueva; las de las hojas se detienen
        nodo_de[activa] = np.repeat(ids, largos)
        hoja = (largos <= 1) | (nivel >= max_profundidad)
        activa[activa] = np.repeat(~hoja, largos)

    # ---- Juntar los niveles en arreglos planos ----
    inicio = np.concatenate(niv_inicio).astype(np.int32)
    fin = np.concatenate(niv_fin).astype(np.int32)
    padre = np.concatenate(niv_padre)
    octante = np.concatenate(niv_octante)
    centro = np.concatenate(niv_centro)
    lado = np.concatenate(niv_lado)
    hijos = np.full((total, 8), -1, dtype=np.int32)
    no_raiz = np.arange(1, total)
    hijos[padre[1:], octante[1:]] = no_raiz

    # ---- Masa y centro de masa, de abajo hacia arriba ----
    # Hojas: suma de sus partículas, en orden (np.add.at suma en el orden dado)
    m = np.zeros(total)
    suma_mr = np.zeros((total, 3))
    np.add.at(m, nodo_de, masa)
    np.add.at(suma_mr, nodo_de, masa[:, None] * pos)
    com = np.zeros((total, 3))
    # Del nivel más profundo a la raíz: cerrar el nivel y sumarlo a los padres.
    # Los hijos de cada padre están en orden de octante: mismo orden que en C.
    for nivel in range(len(primer_id) - 1, -1, -1):
        ids = np.arange(primer_id[nivel], primer_id[nivel] + len(niv_inicio[nivel]))
        com[ids] = suma_mr[ids] / m[ids, None]
        if nivel > 0:
            np.add.at(m, padre[ids], m[ids])
            np.add.at(suma_mr, padre[ids], m[ids, None] * com[ids])

    return Octree(hijos=hijos, inicio=inicio, fin=fin, masa=m, com=com,
                  centro=centro, lado=lado, es_hoja=np.all(hijos == -1, axis=1),
                  profundidad=len(primer_id) - 1)
