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
from matplotlib.figure import Figure

from data.formato import escribir_particulas, leer_particulas
from data.generador import DISTRIBUCIONES, generar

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
SIN_VENTANA = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Cancelado(Exception):
    pass


class Interfaz:
    def __init__(self, root):
        self.root = root
        root.title("Barnes-Hut: simulación de N cuerpos")
        root.geometry("1200x780")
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

        def campo(texto, variable, valores=None):
            ttk.Label(panel, text=texto).pack(anchor="w", pady=(6, 0))
            if valores:
                w = ttk.Combobox(panel, textvariable=variable, values=valores, state="readonly", width=26)
            else:
                w = ttk.Entry(panel, textvariable=variable, width=29)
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
        self.archivo = None

        campo("Versión", self.version, list(VERSIONES))
        dist = campo("Distribución", self.dist, sorted(DISTRIBUCIONES) + [ARCHIVO_PROPIO])
        dist.bind("<<ComboboxSelected>>", self._elegir_archivo)
        campo("Número de partículas (N)", self.n)
        campo("Hilos o procesos", self.trabajadores)
        campo("θ (criterio de apertura)", self.theta)
        campo("dt (usar 0.0005 en concentrado)", self.dt)
        campo("Cuadros de la animación", self.num_cuadros)
        campo("Pasos entre cuadros", self.pasos)
        vista = campo("Vista", self.vista, ["2D", "3D"])
        vista.bind("<<ComboboxSelected>>", lambda e: self._preparar_ejes())

        ttk.Frame(panel, height=10).pack()
        self.boton_correr = ttk.Button(panel, text="▶  Simular", command=self.simular)
        self.boton_verificar = ttk.Button(panel, text="Verificar contra suma directa", command=self.verificar)
        self.boton_detener = ttk.Button(panel, text="■  Detener", command=self.detener, state="disabled")
        for b in (self.boton_correr, self.boton_verificar, self.boton_detener):
            b.pack(fill="x", pady=2)

        self.estado = tk.StringVar(value="Listo")
        ttk.Label(panel, textvariable=self.estado, wraplength=210).pack(anchor="w", pady=8)

    def _crear_grafica(self):
        derecha = ttk.Frame(self.root)
        derecha.pack(side="right", fill="both", expand=True)

        abajo = ttk.Frame(derecha, padding=(8, 0, 8, 8))
        abajo.pack(side="bottom", fill="x")
        reproduccion = ttk.Frame(abajo)
        reproduccion.pack(fill="x")
        self.boton_pausa = ttk.Button(reproduccion, text="Reproducir", command=self._pausar)
        self.boton_pausa.pack(side="left")
        self.deslizador = ttk.Scale(reproduccion, from_=0, to=0, command=self._mover_deslizador)
        self.deslizador.pack(side="left", fill="x", expand=True, padx=8)

        ttk.Label(abajo, text="Salida del programa (tiempos por fase e interacciones):").pack(anchor="w")
        self.texto = tk.Text(abajo, height=11, font=("Consolas", 9))
        self.texto.pack(fill="x")

        self.figura = Figure(figsize=(7, 5), layout="tight")
        self.lienzo = FigureCanvasTkAgg(self.figura, master=derecha)
        NavigationToolbar2Tk(self.lienzo, derecha, pack_toolbar=False).pack(side="bottom", fill="x")
        self.lienzo.get_tk_widget().pack(side="top", fill="both", expand=True)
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
        if not self.cuadros:
            self.ejes.set_title("Elija las opciones y presione Simular")
            self.puntos = None
            self.lienzo.draw_idle()
            return
        # Un cubo que contiene a casi todas las partículas (percentiles 1 y 99)
        todas = np.concatenate(self.cuadros)
        bajo, alto = np.percentile(todas, 1, axis=0), np.percentile(todas, 99, axis=0)
        centro, mitad = (bajo + alto) / 2, max((alto - bajo).max() / 2 * 1.1, 1e-6)
        inicial = self.cuadros[0]
        if self.en_3d:
            self.puntos = self.ejes.scatter(*inicial.T, s=1.5, c=self.colores, cmap="coolwarm", alpha=0.7)
            self.ejes.set_zlim(centro[2] - mitad, centro[2] + mitad)
        else:
            self.puntos = self.ejes.scatter(inicial[:, 0], inicial[:, 1], s=1.5, c=self.colores,
                                            cmap="coolwarm", alpha=0.7)
            self.ejes.set_aspect("equal")
        self.ejes.set_xlim(centro[0] - mitad, centro[0] + mitad)
        self.ejes.set_ylim(centro[1] - mitad, centro[1] + mitad)
        self._dibujar(self.actual)

    def _dibujar(self, i):
        if self.puntos is None or not self.cuadros:
            return
        self.actual = i
        pos = self.cuadros[i]
        if self.en_3d:
            self.puntos._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        else:
            self.puntos.set_offsets(pos[:, :2])
        self.ejes.set_title(f"cuadro {i} de {len(self.cuadros) - 1}")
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
        self.boton_correr.config(state="disabled")
        self.boton_verificar.config(state="disabled")
        self.boton_detener.config(state="normal")
        self.hilo = threading.Thread(target=self._trabajar, args=(tarea, opciones), daemon=True)
        self.hilo.start()

    def simular(self):
        self.reproduciendo = False
        self.boton_pausa.config(text="Reproducir")
        self.cuadros, self.actual = [], 0
        self.deslizador.config(to=0)
        self._preparar_ejes()
        self._lanzar(self._tarea_simular)

    def verificar(self):
        self._lanzar(self._tarea_verificar)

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

    # ------------------------------------------------------------------ cola
    def _atender_mensajes(self):
        while not self.mensajes.empty():
            tipo, dato = self.mensajes.get()
            if tipo == "estado":
                self.estado.set(dato)
            elif tipo == "salida":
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
                self.boton_correr.config(state="normal")
                self.boton_verificar.config(state="normal")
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
