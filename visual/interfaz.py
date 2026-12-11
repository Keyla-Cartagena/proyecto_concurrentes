"""Interfaz gráfica para ejecutar y ver la simulación.

La ventana no calcula nada de la física: genera (o carga) un archivo N x 7,
corre la versión elegida por tramos cortos con --final, igual que
visual/cuadros.py, y dibuja cada cuadro a medida que sale.

Uso (desde la raíz del proyecto):
    python -m visual.interfaz

Las versiones en C, MPI y CUDA se compilan y se ejecutan dentro de WSL Ubuntu.
Usa Tkinter (incluido con Python), NumPy y matplotlib; no necesita internet.
"""

import ctypes
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from data.formato import escribir_particulas, leer_particulas
from data.generador import DISTRIBUCIONES, generar
from visual.analisis import celdas_del_octree, leer_metricas, tramos_morton

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Rutas relativas y con "/": sirven igual en Windows y dentro de WSL
CARPETA = "data/generated/interfaz"
WSL = ["wsl", "-d", "Ubuntu"] if os.name == "nt" else []

# nombre -> (comando, destino de make en WSL, qué significa "trabajadores")
VERSIONES = {
    "Python (1 proceso)": ([sys.executable, "-m", "python_mp.bh"], None, None),
    "Python multiprocessing": ([sys.executable, "-m", "python_mp.bh_mp"], None, "--procesos"),
    "Secuencial en C": (WSL + ["./secuencial/bh_secuencial"], ("secuencial", "bh_secuencial"), None),
    "OpenMP": (WSL + ["./openmp/bh_openmp"], ("openmp", "bh_openmp"), "--hilos"),
    "MPI": (WSL + ["mpirun", "--oversubscribe", "-np", "{P}", "./mpi/bh_mpi"], ("mpi", "bh_mpi"), "mpi"),
    "CUDA": (WSL + ["./cuda/bh_cuda"], ("cuda", "bh_cuda"), None),
}
ARCHIVO_PROPIO = "archivo propio..."
COLOR_LADO = "lado inicial"
COLOR_MORTON = "tramos Morton"
COLOR_VELOCIDAD = "velocidad"
FONDO = "#0b1020"  # fondo oscuro de la gráfica
PASOS_COMPARAR = 3
SIN_VENTANA = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Cancelado(Exception):
    pass


class Interfaz:
    def __init__(self, root):
        self.root = root
        root.title("Barnes-Hut: simulación de N cuerpos")
        root.geometry("1280x860")
        estilo = ttk.Style(root)
        estilo.theme_use("clam")
        estilo.configure("Titulo.TLabel", font=("Segoe UI", 9), foreground="#5a6378")
        estilo.configure("Valor.TLabel", font=("Segoe UI", 15, "bold"), foreground="#1c2a5e")
        estilo.configure("Principal.TButton", font=("Segoe UI", 10, "bold"))
        root.protocol("WM_DELETE_WINDOW", self.cerrar)

        self.mensajes = queue.Queue()
        self.cuadros = []
        self.colores = None
        self.actual = 0
        self.reproduciendo = False
        self.hilo = None
        self.proceso = None
        self.cancelar = threading.Event()

        self._crear_controles()
        self._crear_grafica()
        self._atender_mensajes()
        self._animar()

    # ------------------------------------------------------------------ ventana
    def _crear_controles(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side="left", fill="y")

        def grupo(titulo):
            marco = ttk.LabelFrame(panel, text=titulo, padding=8)
            marco.pack(fill="x", pady=(0, 6))
            return marco

        def campo(marco, texto, variable, valores=None):
            ttk.Label(marco, text=texto).pack(anchor="w", pady=(3, 0))
            if valores:
                w = ttk.Combobox(marco, textvariable=variable, values=valores, state="readonly", width=26)
            else:
                w = ttk.Entry(marco, textvariable=variable, width=29)
            w.pack(anchor="w")
            return w

        self.version = tk.StringVar(value="OpenMP")
        self.dist = tk.StringVar(value="dos_cumulos")
        self.n = tk.StringVar(value="5000")
        self.trabajadores = tk.StringVar(value="8")
        self.theta = tk.StringVar(value="0.5")
        self.dt = tk.StringVar(value="0.001")
        self.num_cuadros = tk.StringVar(value="60")
        self.pasos = tk.StringVar(value="10")
        self.vista = tk.StringVar(value="2D")
        self.color = tk.StringVar(value=COLOR_LADO)
        self.ver_celdas = tk.BooleanVar(value=False)
        self.nivel = tk.IntVar(value=5)
        self.archivo = None

        self.boton_correr = ttk.Button(panel, text="▶  Simular", command=self.simular, style="Principal.TButton")
        self.boton_comparar = ttk.Button(panel, text="Comparar versiones", command=self.comparar)
        self.boton_verificar = ttk.Button(panel, text="Verificar contra suma directa", command=self.verificar)
        self.boton_detener = ttk.Button(panel, text="■  Detener", command=self.detener, state="disabled")
        self.botones = (self.boton_correr, self.boton_comparar, self.boton_verificar)
        for boton in (*self.botones, self.boton_detener):
            boton.pack(fill="x", pady=2)

        self.estado = tk.StringVar(value="Listo")
        ttk.Label(panel, textvariable=self.estado, wraplength=210).pack(anchor="w", pady=6)

        simulacion = grupo("Simulación")
        campo(simulacion, "Versión", self.version, list(VERSIONES))
        dist = campo(simulacion, "Distribución", self.dist, sorted(DISTRIBUCIONES) + [ARCHIVO_PROPIO])
        dist.bind("<<ComboboxSelected>>", self._elegir_archivo)
        campo(simulacion, "Número de partículas (N)", self.n)
        campo(simulacion, "Hilos o procesos", self.trabajadores)

        parametros = grupo("Parámetros")
        campo(parametros, "θ (criterio de apertura)", self.theta)
        campo(parametros, "dt (usar 0.0005 en concentrado)", self.dt)
        campo(parametros, "Cuadros de la animación", self.num_cuadros)
        campo(parametros, "Pasos entre cuadros", self.pasos)

        ver = grupo("Qué se ve")
        for texto, variable, valores in (("Vista", self.vista, ["2D", "3D"]),
                                         ("Color", self.color, [COLOR_LADO, COLOR_MORTON, COLOR_VELOCIDAD])):
            lista = campo(ver, texto, variable, valores)
            lista.bind("<<ComboboxSelected>>", lambda e: self._preparar_ejes())
        ttk.Checkbutton(ver, text="Celdas del octree (solo 2D)", variable=self.ver_celdas,
                        command=self._preparar_ejes).pack(anchor="w", pady=(6, 0))
        fila = ttk.Frame(ver)
        fila.pack(anchor="w")
        ttk.Label(fila, text="Nivel del árbol").pack(side="left")
        ttk.Spinbox(fila, from_=1, to=10, width=5, textvariable=self.nivel, state="readonly",
                    command=self._preparar_ejes).pack(side="left", padx=6)

    def _crear_grafica(self):
        derecha = ttk.Frame(self.root)
        derecha.pack(side="right", fill="both", expand=True)

        tarjetas = ttk.Frame(derecha, padding=(8, 8, 8, 4))
        tarjetas.pack(side="top", fill="x")
        self.metricas = {}
        for clave, titulo in (("t_paso", "Tiempo por paso"), ("interacciones", "Interacciones por partícula"),
                              ("maximo", "Máximo de interacciones"), ("octree", "Octree: nodos / profundidad")):
            marco = ttk.Frame(tarjetas, relief="solid", borderwidth=1, padding=(12, 4))
            marco.pack(side="left", fill="x", expand=True, padx=3)
            ttk.Label(marco, text=titulo, style="Titulo.TLabel").pack(anchor="w")
            self.metricas[clave] = tk.StringVar(value="–")
            ttk.Label(marco, textvariable=self.metricas[clave], style="Valor.TLabel").pack(anchor="w")

        abajo = ttk.Frame(derecha, padding=(8, 0, 8, 8))
        abajo.pack(side="bottom", fill="x")
        reproduccion = ttk.Frame(abajo)
        reproduccion.pack(fill="x")
        self.boton_pausa = ttk.Button(reproduccion, text="Reproducir", command=self._pausar)
        self.boton_pausa.pack(side="left")
        self.deslizador = ttk.Scale(reproduccion, from_=0, to=0, command=self._mover_deslizador)
        self.deslizador.pack(side="left", fill="x", expand=True, padx=8)

        ttk.Label(abajo, text="Salida del programa (tiempos por fase e interacciones):").pack(anchor="w")
        self.texto = tk.Text(abajo, height=7, font=("Consolas", 9))
        self.texto.pack(fill="x")

        self.pestanas = ttk.Notebook(derecha)
        self.pestanas.pack(side="top", fill="both", expand=True, padx=8, pady=4)
        animacion, comparacion = ttk.Frame(self.pestanas), ttk.Frame(self.pestanas)
        self.pestanas.add(animacion, text="  Animación  ")
        self.pestanas.add(comparacion, text="  Comparación de versiones  ")

        self.figura = Figure(figsize=(5, 3), layout="tight", facecolor=FONDO)
        self.lienzo = FigureCanvasTkAgg(self.figura, master=animacion)
        NavigationToolbar2Tk(self.lienzo, animacion, pack_toolbar=False).pack(side="bottom", fill="x")
        self.lienzo.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.figura_comparar = Figure(figsize=(5, 3), layout="tight")
        self.lienzo_comparar = FigureCanvasTkAgg(self.figura_comparar, master=comparacion)
        self.lienzo_comparar.get_tk_widget().pack(fill="both", expand=True)
        self._preparar_ejes()

    def _elegir_archivo(self, _evento):
        if self.dist.get() != ARCHIVO_PROPIO:
            return
        ruta = filedialog.askopenfilename(title="Archivo de partículas (N filas x 7 columnas)")
        if ruta:
            self.archivo = ruta
            self.estado.set(f"Archivo: {os.path.basename(ruta)}")
        else:
            self.dist.set("dos_cumulos")

    # ------------------------------------------------------------------ dibujo
    def _preparar_ejes(self):
        self.figura.clear()
        self.en_3d = self.vista.get() == "3D"
        self.ejes = self.figura.add_subplot(projection="3d" if self.en_3d else None)
        self.ejes.set_facecolor(FONDO)
        self.ejes.tick_params(colors="#8d97b5", labelsize=8)
        self.puntos, self.celdas = None, None
        if not self.cuadros:
            self.ejes.set_title("Elija las opciones y presione Simular", color="white")
            self.lienzo.draw_idle()
            return
        # Un cubo que contiene a casi todas las partículas (percentiles 1 y 99)
        todas = np.concatenate(self.cuadros)
        bajo, alto = np.percentile(todas, 1, axis=0), np.percentile(todas, 99, axis=0)
        centro, mitad = (bajo + alto) / 2, max((alto - bajo).max() / 2 * 1.1, 1e-6)
        inicial = self.cuadros[0]
        if self.en_3d:
            for eje in (self.ejes.xaxis, self.ejes.yaxis, self.ejes.zaxis):
                eje.set_pane_color(FONDO)
            self.puntos = self.ejes.scatter(*inicial.T, s=1.5, alpha=0.8)
            self.ejes.set_zlim(centro[2] - mitad, centro[2] + mitad)
        else:
            self.puntos = self.ejes.scatter(inicial[:, 0], inicial[:, 1], s=1.5, alpha=0.8)
            self.ejes.set_aspect("equal")
        self.ejes.set_xlim(centro[0] - mitad, centro[0] + mitad)
        self.ejes.set_ylim(centro[1] - mitad, centro[1] + mitad)
        self._dibujar(self.actual)

    def _colorear(self, i):
        pos, modo = self.cuadros[i], self.color.get()
        if modo == COLOR_MORTON:
            partes = int(self.trabajadores.get()) if self.trabajadores.get().isdigit() else 8
            partes = max(partes, 1)
            self.puntos.set_cmap("turbo")
            valores, limite = tramos_morton(pos, partes), max(partes - 1, 1)
        elif modo == COLOR_VELOCIDAD:
            self.puntos.set_cmap("plasma")
            valores = np.linalg.norm(pos - self.cuadros[max(i - 1, 0)], axis=1)  # desplazamiento
            limite = max(float(np.percentile(valores, 98)), 1e-12)
        else:
            self.puntos.set_cmap("coolwarm")
            valores, limite = self.colores, len(self.colores) - 1
        self.puntos.set_array(np.asarray(valores, dtype=float))
        self.puntos.set_clim(0, limite)

    def _dibujar(self, i):
        if self.puntos is None or not self.cuadros:
            return
        self.actual = i
        pos = self.cuadros[i]
        if self.en_3d:
            self.puntos._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        else:
            self.puntos.set_offsets(pos[:, :2])
        self._colorear(i)
        if self.celdas is not None:
            self.celdas.remove()
            self.celdas = None
        if self.ver_celdas.get() and not self.en_3d:
            cuadrados = [Rectangle((x, y), lado, lado) for x, y, lado in celdas_del_octree(pos, self.nivel.get())]
            self.celdas = self.ejes.add_collection(
                PatchCollection(cuadrados, facecolor="none", edgecolor="#5b6a99", linewidth=0.5))
        self.ejes.set_title(f"cuadro {i} de {len(self.cuadros) - 1}", color="white")
        self.lienzo.draw_idle()

    def _animar(self):
        if self.reproduciendo and len(self.cuadros) > 1:
            self.deslizador.set((self.actual + 1) % len(self.cuadros))
        self.root.after(100, self._animar)

    def _mover_deslizador(self, valor):
        if self.cuadros:
            self._dibujar(min(int(float(valor)), len(self.cuadros) - 1))

    def _pausar(self):
        self.reproduciendo = not self.reproduciendo
        self.boton_pausa.config(text="Pausa" if self.reproduciendo else "Reproducir")

    # ------------------------------------------------------------------ ejecución
    def _leer_opciones(self):
        o = {"version": self.version.get(), "dist": self.dist.get(), "archivo": self.archivo,
             "n": int(self.n.get()), "trabajadores": int(self.trabajadores.get()),
             "theta": float(self.theta.get()), "dt": float(self.dt.get()),
             "cuadros": int(self.num_cuadros.get()), "pasos": int(self.pasos.get())}
        if min(o["n"], o["trabajadores"], o["cuadros"], o["pasos"]) < 1 or o["theta"] < 0 or o["dt"] <= 0:
            raise ValueError("N, trabajadores, cuadros, pasos y dt deben ser positivos y θ no negativo")
        return o

    def _lanzar(self, tarea):
        if self.hilo and self.hilo.is_alive():
            return
        try:
            opciones = self._leer_opciones()
        except ValueError as error:
            messagebox.showerror("Opciones no válidas", str(error))
            return
        self.cancelar.clear()
        self.texto.delete("1.0", "end")
        for boton in self.botones:
            boton.config(state="disabled")
        self.boton_detener.config(state="normal")
        self.hilo = threading.Thread(target=self._trabajar, args=(tarea, opciones), daemon=True)
        self.hilo.start()

    def simular(self):
        self.reproduciendo = False
        self.boton_pausa.config(text="Reproducir")
        self.cuadros, self.actual = [], 0
        self.deslizador.config(to=0)
        for valor in self.metricas.values():
            valor.set("–")
        self.pestanas.select(0)
        self._preparar_ejes()
        self._lanzar(self._tarea_simular)

    def verificar(self):
        self._lanzar(self._tarea_verificar)

    def comparar(self):
        self.pestanas.select(1)
        self._lanzar(self._tarea_comparar)

    def detener(self):
        self.cancelar.set()
        if self.proceso and self.proceso.poll() is None:
            self.proceso.kill()

    def cerrar(self):
        self.detener()
        self.root.destroy()

    # Lo que sigue corre en un hilo aparte: solo se comunica con la ventana por la cola
    def _trabajar(self, tarea, opciones):
        try:
            tarea(opciones)
        except Cancelado:
            self.mensajes.put(("estado", "Detenido"))
        except Exception as error:  # cualquier fallo se muestra en la ventana
            self.mensajes.put(("error", str(error)))
        finally:
            self.mensajes.put(("fin", None))

    def _ejecutar(self, comando, fallo_permitido=False):
        if self.cancelar.is_set():
            raise Cancelado
        entorno = dict(os.environ, PYTHONIOENCODING="utf-8")
        self.proceso = subprocess.Popen(comando, cwd=RAIZ, env=entorno, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", creationflags=SIN_VENTANA)
        salida, _ = self.proceso.communicate()
        if self.cancelar.is_set():
            raise Cancelado
        if self.proceso.returncode != 0 and not fallo_permitido:
            raise RuntimeError(f"falló: {' '.join(comando)}\n\n{salida[-1500:]}")
        return salida

    def _preparar_entrada(self, o):
        os.makedirs(os.path.join(RAIZ, CARPETA), exist_ok=True)
        entrada = f"{CARPETA}/cuadro_000.txt"
        if o["dist"] == ARCHIVO_PROPIO:
            shutil.copyfile(o["archivo"], os.path.join(RAIZ, entrada))
        else:
            escribir_particulas(os.path.join(RAIZ, entrada), *generar(o["dist"], o["n"]))
        return entrada

    def _comando(self, o):
        base, make, bandera = VERSIONES[o["version"]]
        if make:  # compila si hace falta (make no hace nada si ya está al día)
            self.mensajes.put(("estado", "Compilando (si hace falta)..."))
            self._ejecutar(WSL + ["make", "-s", "-C", make[0], make[1]])
        comando = [str(o["trabajadores"]) if parte == "{P}" else parte for parte in base]
        opciones = ["--theta", str(o["theta"])]
        if bandera and bandera != "mpi":
            opciones += [bandera, str(o["trabajadores"])]
        return comando, opciones

    def _tarea_simular(self, o):
        self.mensajes.put(("estado", "Generando partículas..."))
        entrada = self._preparar_entrada(o)
        comando, opciones = self._comando(o)
        pos = leer_particulas(os.path.join(RAIZ, entrada))[0]
        self.mensajes.put(("inicio", pos))
        inicio = time.perf_counter()
        for i in range(1, o["cuadros"] + 1):
            salida = f"{CARPETA}/cuadro_{i:03d}.txt"
            texto = self._ejecutar(comando + [f"{CARPETA}/cuadro_{i - 1:03d}.txt"] + opciones +
                                   ["--pasos", str(o["pasos"]), "--dt", str(o["dt"]), "--final", salida])
            pos = leer_particulas(os.path.join(RAIZ, salida))[0]
            self.mensajes.put(("cuadro", pos))
            self.mensajes.put(("salida", texto))
            self.mensajes.put(("estado", f"Cuadro {i} de {o['cuadros']}"))
        self.mensajes.put(("estado", f"Terminado en {time.perf_counter() - inicio:.1f} s "
                                     "(incluye arrancar el programa y escribir cada cuadro)"))

    def _tarea_verificar(self, o):
        self.mensajes.put(("estado", "Generando partículas..."))
        entrada = self._preparar_entrada(o)
        n = len(leer_particulas(os.path.join(RAIZ, entrada))[2])
        if n > 20000:
            raise ValueError("la suma directa es O(N²): use N de 20 000 o menos")
        comando, opciones = self._comando(o)
        acc = f"{CARPETA}/acc.txt"
        self.mensajes.put(("estado", "Calculando fuerzas y comparando..."))
        salida = self._ejecutar(comando + [entrada] + opciones + ["--salida", acc])
        informe = self._ejecutar([sys.executable, "-m", "reference.verificar", entrada, acc], fallo_permitido=True)
        self.mensajes.put(("salida", informe + "\n" + salida))
        self.mensajes.put(("estado", "Verificación terminada"))

    def _tarea_comparar(self, o):
        """Corre las seis versiones sobre los mismos datos y junta el tiempo por paso
        que reporta cada programa (sin contar arranque ni lectura de archivos)."""
        self.mensajes.put(("estado", "Generando partículas..."))
        entrada = self._preparar_entrada(o)
        tiempos = {}
        for version in VERSIONES:
            try:
                comando, opciones = self._comando(dict(o, version=version))
                self.mensajes.put(("estado", f"Midiendo {version}..."))
                salida = self._ejecutar(comando + [entrada] + opciones +
                                        ["--pasos", str(PASOS_COMPARAR), "--dt", str(o["dt"])])
                tiempos[version] = leer_metricas(salida)["t_paso"]
            except (RuntimeError, KeyError) as error:  # una versión sin compilador o GPU no detiene a las demás
                self.mensajes.put(("salida", f"{version}: {error}"))
                continue
            self.mensajes.put(("comparacion", dict(tiempos)))
        self.mensajes.put(("estado", "Comparación terminada (una sola corrida de cada versión)"))

    def _dibujar_comparacion(self, tiempos):
        self.figura_comparar.clear()
        ejes = self.figura_comparar.add_subplot()
        nombres = list(tiempos)
        barras = ejes.barh(nombres, [tiempos[v] for v in nombres], color="#3b5bdb")
        base = tiempos.get("Secuencial en C")
        etiquetas = [f"{tiempos[v]:.4f} s" + (f"  ({base / tiempos[v]:.1f}×)" if base and tiempos[v] > 0 else "")
                     for v in nombres]
        ejes.bar_label(barras, labels=etiquetas, padding=4, fontsize=9)
        ejes.set_xscale("log")
        ejes.set_xlim(min(tiempos.values()) / 3, max(tiempos.values()) * 12)  # espacio para el texto
        ejes.invert_yaxis()
        ejes.set_xlabel("segundos por paso (escala log); (×) = speedup frente a la secuencial en C", fontsize=9)
        ejes.set_title(f"N = {self.n.get()}, {self.trabajadores.get()} hilos o procesos, {PASOS_COMPARAR} pasos")
        self.lienzo_comparar.draw_idle()
        self.texto.delete("1.0", "end")
        for nombre, etiqueta in zip(nombres, etiquetas):
            self.texto.insert("end", f"{nombre:<24}{etiqueta}\n")

    def _mostrar_metricas(self, texto):
        m = leer_metricas(texto)
        if "t_paso" in m:
            self.metricas["t_paso"].set(f"{m['t_paso'] * 1000:.1f} ms")
        if "interacciones" in m:
            self.metricas["interacciones"].set(f"{m['interacciones'][0]:.0f}")
            self.metricas["maximo"].set(f"{m['interacciones'][1]:.0f}")
        if "octree" in m:
            self.metricas["octree"].set(f"{m['octree'][0]:.0f} / {m['octree'][1]:.0f}")

    # ------------------------------------------------------------------ cola
    def _atender_mensajes(self):
        while not self.mensajes.empty():
            tipo, dato = self.mensajes.get()
            if tipo == "estado":
                self.estado.set(dato)
            elif tipo == "comparacion":
                self._dibujar_comparacion(dato)
            elif tipo == "salida":
                self._mostrar_metricas(dato)
                self.texto.delete("1.0", "end")
                self.texto.insert("end", dato)
            elif tipo == "inicio":
                self.cuadros, self.actual = [dato], 0
                # color según la posición x inicial: se ve cómo se mezclan
                self.colores = np.argsort(np.argsort(dato[:, 0]))
                self._preparar_ejes()
            elif tipo == "cuadro":
                self.cuadros.append(dato)
                self.deslizador.config(to=len(self.cuadros) - 1)
                self.deslizador.set(len(self.cuadros) - 1)
            elif tipo == "error":
                self.estado.set("Error")
                self.texto.delete("1.0", "end")
                self.texto.insert("end", dato)
            elif tipo == "fin":
                for boton in self.botones:
                    boton.config(state="normal")
                self.boton_detener.config(state="disabled")
                if len(self.cuadros) > 1:
                    self._preparar_ejes()  # ajusta los límites a toda la animación
                    if not self.reproduciendo and not self.cancelar.is_set():
                        self._pausar()
        self.root.after(50, self._atender_mensajes)


def main():
    if os.name == "nt":  # texto nítido en pantallas con escala
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    Interfaz(root)
    root.mainloop()


if __name__ == "__main__":
    main()
