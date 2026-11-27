"""
Fuerzas de Barnes-Hut en NumPy con RECORRIDO POR GRUPOS.

En C cada partícula recorre el árbol sola. En Python un ciclo por partícula y
por nodo sería unas mil veces más lento, así que se cambia la unidad de trabajo:

1. GRUPOS. Las partículas (ya en orden Morton) se juntan de a `tam_grupo`
   consecutivas: el orden Morton garantiza que están cerca en el espacio.
   Cada grupo tiene una caja (mínimo y máximo de sus posiciones).

2. RECORRIDO DEL GRUPO. El grupo recorre el árbol una sola vez y arma su
   LISTA DE INTERACCIÓN: celdas aproximadas por su centro de masa y
   partículas exactas (las de las hojas que hubo que abrir).
   Criterio de apertura con la distancia del centro de masa a la CAJA del
   grupo, que es la menor distancia a cualquiera de sus partículas:

        lado^2 < theta^2 * d_caja^2    ->  se aproxima la celda

   Si se cumple para la caja, se cumple para cada partícula del grupo: el
   criterio es más estricto que el de C (se abren algunas celdas de más), así
   que hay más interacciones y, en general, menos error. No es una garantía
   partícula por partícula: el conjunto de celdas aproximadas es distinto.
   Una celda que contiene partículas del grupo siempre se abre (como en C).
   Con theta = 0 nunca se aproxima nada: se obtiene la suma directa.

   El recorrido no usa pila ni recursión: avanza por niveles para TODOS los
   grupos de un lote a la vez. La "frontera" es una lista de parejas
   (grupo, nodo); en cada vuelta se decide para todas a la vez si se
   aproximan, se suman exactas (hojas) o se abren (se reemplazan por sus hijos).

3. EVALUACIÓN VECTORIZADA. Cada fuente de la lista se compara con las
   `tam_grupo` partículas del grupo en una sola operación de arreglos.

Aceleración (G = 1):  a_i += m * d / (|d|^2 + eps^2)^(3/2),  d = r_fuente - r_i.
Una partícula frente a sí misma tiene d = 0 y no suma nada.
"""

import numpy as np

TAM_GRUPO = 16          # partículas por grupo (medido: 8, 16 y 32; con 32 escala peor)
GRUPOS_POR_LOTE = 8     # grupos que se recorren juntos (medido con N = 200 000 y 1 y 8 procesos)
FUENTES_POR_TRAMO = 512  # fuentes evaluadas a la vez contra un grupo (arreglos de 16 x 512: 64 KB)


def expandir_tramos(inicios, fines):
    """Todos los índices de los tramos [inicio, fin): concatenados, en orden."""
    largos = fines - inicios
    total = int(largos.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    # posición k dentro de su tramo = k - (comienzo del tramo en la salida)
    comienzo = np.repeat(np.cumsum(largos) - largos, largos)
    return np.repeat(inicios.astype(np.int64), largos) + (np.arange(total) - comienzo)


def listas_de_interaccion(arbol, caja_min, caja_max, g_ini, g_fin, theta):
    """Recorre el árbol para un lote de grupos a la vez.

    caja_min, caja_max : (G, 3) caja de cada grupo
    g_ini, g_fin       : (G,) tramo de partículas de cada grupo
    Devuelve dos listas de parejas (grupo, nodo):
      celdas aproximadas por su centro de masa y hojas que se suman exactas."""
    theta2 = theta * theta
    es_hoja = arbol.es_hoja
    grupos = np.arange(len(g_ini))
    nodos = np.zeros(len(g_ini), dtype=np.int64)  # todos empiezan en la raíz

    celdas_g, celdas_n, hojas_g, hojas_n = [], [], [], []
    while len(nodos) > 0:
        hoja = es_hoja[nodos]
        # ¿El nodo contiene partículas del grupo? (tramos que se cruzan)
        contiene = (arbol.inicio[nodos] < g_fin[grupos]) & (arbol.fin[nodos] > g_ini[grupos])

        # Distancia del centro de masa a la caja del grupo (0 si está dentro)
        com = arbol.com[nodos]
        fuera = np.maximum(np.maximum(caja_min[grupos] - com, com - caja_max[grupos]), 0.0)
        d2 = np.einsum("kc,kc->k", fuera, fuera)
        lado = arbol.lado[nodos]
        aproximar = ~hoja & ~contiene & (lado * lado < theta2 * d2)
        abrir = ~hoja & ~aproximar

        celdas_g.append(grupos[aproximar])
        celdas_n.append(nodos[aproximar])
        hojas_g.append(grupos[hoja])
        hojas_n.append(nodos[hoja])

        # Abrir: cada nodo se reemplaza por sus hijos que existen
        hijos = arbol.hijos[nodos[abrir]]          # (k, 8)
        existe = hijos >= 0
        grupos = np.repeat(grupos[abrir], existe.sum(axis=1))
        nodos = hijos[existe].astype(np.int64)    # fila por fila: mismo orden que grupos

    return (np.concatenate(celdas_g), np.concatenate(celdas_n),
            np.concatenate(hojas_g), np.concatenate(hojas_n))


def aceleraciones_lote(arbol, pos, masa, primer_grupo, ultimo_grupo, theta, eps, tam_grupo,
                       fuentes_por_tramo=None):
    """Aceleraciones de las partículas de los grupos [primer_grupo, ultimo_grupo).

    Devuelve (acc (k, 3), interacciones (k,)) para esas k partículas."""
    n = len(masa)
    g_ini = np.arange(primer_grupo, ultimo_grupo) * tam_grupo
    g_fin = np.minimum(g_ini + tam_grupo, n)
    num_grupos = len(g_ini)

    # Partículas de cada grupo en una matriz (G, tam_grupo); el último grupo
    # puede quedar incompleto: se rellena repitiendo su última partícula y
    # esos resultados se descartan al final.
    idx = np.minimum(g_ini[:, None] + np.arange(tam_grupo), g_fin[:, None] - 1)
    gx, gy, gz = pos[idx, 0], pos[idx, 1], pos[idx, 2]
    caja_min = np.stack([gx.min(axis=1), gy.min(axis=1), gz.min(axis=1)], axis=1)
    caja_max = np.stack([gx.max(axis=1), gy.max(axis=1), gz.max(axis=1)], axis=1)

    cg, cn, hg, hn = listas_de_interaccion(arbol, caja_min, caja_max, g_ini, g_fin, theta)

    # ---- Fuentes: celdas (centro de masa) + partículas de las hojas abiertas ----
    largos = arbol.fin[hn] - arbol.inicio[hn]
    particulas = expandir_tramos(arbol.inicio[hn], arbol.fin[hn])
    fuente_g = np.concatenate([cg, np.repeat(hg, largos)])
    fuente_pos = np.concatenate([arbol.com[cn], pos[particulas]])
    fuente_m = np.concatenate([arbol.masa[cn], masa[particulas]])

    # Ordenar las fuentes por grupo: cada grupo queda en un tramo contiguo
    orden = np.argsort(fuente_g, kind="stable")
    fuente_g, fuente_pos, fuente_m = fuente_g[orden], fuente_pos[orden], fuente_m[orden]
    cortes = np.searchsorted(fuente_g, np.arange(num_grupos))
    num_fuentes = np.diff(np.append(cortes, len(fuente_g)))

    # ---- Evaluación, UN GRUPO A LA VEZ y en tramos de fuentes ----
    # Medido: evaluar todo el lote junto crea arreglos de varios MB; con 8
    # procesos a la vez no caben en la caché L3 (16 MB, compartida) y todos
    # esperan a la memoria. Con un grupo y un tramo de fuentes a la vez, cada
    # arreglo es de (partículas del grupo) x FUENTES_POR_TRAMO.
    fx = np.ascontiguousarray(fuente_pos[:, 0])
    fy = np.ascontiguousarray(fuente_pos[:, 1])
    fz = np.ascontiguousarray(fuente_pos[:, 2])
    limites = np.append(cortes, len(fuente_g))
    acc = np.empty((g_fin[-1] - g_ini[0], 3))
    eps2 = eps * eps
    tramo = fuentes_por_tramo or FUENTES_POR_TRAMO
    for k in range(num_grupos):
        p = pos[g_ini[k]:g_fin[k]]  # partículas del grupo (t, 3)
        px, py, pz = p[:, 0, None], p[:, 1, None], p[:, 2, None]
        ax = np.zeros(len(p))
        ay = np.zeros(len(p))
        az = np.zeros(len(p))
        # Las fuentes del grupo se evalúan en tramos de a lo sumo FUENTES_POR_TRAMO
        for a in range(limites[k], limites[k + 1], tramo):
            b = min(a + tramo, limites[k + 1])
            # Matrices (t, fuentes): fila = partícula del grupo, columna = fuente.
            # Las operaciones con out= reutilizan los arreglos: menos memoria temporal.
            dx = fx[a:b] - px
            dy = fy[a:b] - py
            dz = fz[a:b] - pz
            dist2 = dx * dx
            dist2 += dy * dy
            dist2 += dz * dz
            dist2 += eps2
            # f = m / (dist2 * sqrt(dist2)) = m / (|d|^2 + eps^2)^(3/2)
            f = np.sqrt(dist2)
            f *= dist2
            with np.errstate(divide="ignore"):
                np.divide(fuente_m[a:b], f, out=f)
            if eps == 0.0:
                f[dist2 == 0.0] = 0.0  # la partícula frente a sí misma (sin suavizado)
            ax += np.multiply(dx, f, out=dx).sum(axis=1)
            ay += np.multiply(dy, f, out=dy).sum(axis=1)
            az += np.multiply(dz, f, out=dz).sum(axis=1)
        fila = g_ini[k] - g_ini[0]
        acc[fila:fila + len(p), 0] = ax
        acc[fila:fila + len(p), 1] = ay
        acc[fila:fila + len(p), 2] = az

    # Interacciones de cada partícula: las fuentes de su grupo menos ella misma
    interacciones = np.repeat(num_fuentes - 1, g_fin - g_ini)
    return acc, interacciones


def calcular_aceleraciones(arbol, pos, masa, theta, eps, tam_grupo=TAM_GRUPO,
                           grupos_por_lote=GRUPOS_POR_LOTE, primer_grupo=0, ultimo_grupo=None):
    """Aceleraciones de partículas YA ORDENADAS por Morton (las del árbol).

    Se puede pedir solo un rango de grupos [primer_grupo, ultimo_grupo): así
    cada proceso de la versión paralela calcula su parte.
    Devuelve (acc, interacciones) de las partículas de ese rango."""
    n = len(masa)
    total_grupos = (n + tam_grupo - 1) // tam_grupo
    if ultimo_grupo is None:
        ultimo_grupo = total_grupos
    partes_acc, partes_int = [], []
    for g in range(primer_grupo, ultimo_grupo, grupos_por_lote):
        acc, inter = aceleraciones_lote(arbol, pos, masa, g, min(g + grupos_por_lote, ultimo_grupo),
                                        theta, eps, tam_grupo)
        partes_acc.append(acc)
        partes_int.append(inter)
    if not partes_acc:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    return np.concatenate(partes_acc), np.concatenate(partes_int)
