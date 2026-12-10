# Simulación de N cuerpos con Barnes-Hut

Proyecto final de computación concurrente y paralela. Simulación gravitacional de
N partículas con el algoritmo de Barnes-Hut, O(N log N), en una versión
secuencial de referencia y cuatro versiones paralelas:

| Versión | Carpeta | Tecnología | Dónde se ejecuta | Estado |
| --- | --- | --- | --- | --- |
| Secuencial (referencia) | `secuencial/` + `c_common/` | C | WSL Ubuntu | verificada |
| OpenMP | `openmp/` | C + OpenMP | WSL Ubuntu | verificada y medida |
| Python | `python_mp/` | Python + NumPy + multiprocessing | Windows o WSL | verificada y medida |
| MPI | `mpi/` | C + Open MPI | WSL Ubuntu | verificada y medida |
| CUDA | `cuda/` | CUDA + Thrust | Google Colab (GPU T4) | código listo; falta medir en la T4 |

Resultados principales: N = 200 000, θ = 0.5, mediana de 3 corridas, en un Ryzen 7
6800HS con 8 núcleos y 16 hilos lógicos. Todos salen de los CSV de
`benchmarks/resultados/` y están explicados en el informe (`informe/informe.tex`).

| Versión | Speedup con 8 hilos o procesos | Comparado contra | CSV |
| --- | --- | --- | --- |
| OpenMP | 6.2 a 6.7× | secuencial en C | `escalado_openmp.csv` |
| Python multiprocessing | 3.9 a 4.3× | Python con 1 proceso | `escalado_python.csv` |
| MPI | 4.0 a 4.6× | secuencial en C | `escalado_mpi.csv` |

## Índice

1. [Cómo funciona, en una página](#cómo-funciona-en-una-página)
2. [Estructura del repositorio](#estructura-del-repositorio)
3. [Requisitos](#requisitos)
4. [Inicio rápido](#inicio-rápido)
5. [Cada versión](#cada-versión): datos, referencia, secuencial, OpenMP, Python, multiprocessing, MPI y CUDA
6. [Verificación](#verificación)
7. [Reproducir las mediciones](#reproducir-las-mediciones)
8. [Informe](#informe)
9. [Problemas comunes](#problemas-comunes)

## Cómo funciona, en una página

**Física.** G = 1, suavizado gravitacional ε en la fuerza y en el potencial, e
integrador leapfrog kick-drift-kick (KDK). Una celda de lado *s* a distancia *d*
se aproxima por su centro de masa si *s / d* < θ. La celda que contiene a la
propia partícula siempre se abre.

**Datos.** Un archivo de texto con N filas y 7 columnas: `x y z vx vy vz m`. Las
partículas se guardan como arreglos (`pos[N][3]`, `vel[N][3]`, `masa[N]`), nunca
como objetos.

**Las fases de cada paso**, iguales en las cinco versiones:

1. **Orden Morton.** Se calcula la caja que encierra todas las partículas. Cada
   partícula recibe una clave de 63 bits (21 por eje) que intercala los bits de
   x, y, z, y las partículas se ordenan por esa clave.
2. **Árbol.** Con las partículas en orden Morton, **cada celda del octree es un
   tramo contiguo** `[inicio, fin)` del arreglo. El árbol se guarda en arreglos
   planos (`hijos[nodo][8]`, `masa`, `com`, `centro`, `tam`), con una
   profundidad máxima. Masa y centro de masa se calculan de abajo hacia arriba.
3. **Fuerzas.** Cada partícula recorre el árbol con una pila explícita (sin
   recursión) y el criterio θ. El número de interacciones de cada partícula es
   su costo, y MPI lo usa para repartir el trabajo.
4. **Leapfrog.** Medio paso de velocidad, paso de posición, nuevas fuerzas y otro
   medio paso de velocidad.

**Qué paraleliza cada versión:**

| Versión | Idea principal |
| --- | --- |
| OpenMP | El mismo código que la secuencial, compilado con `-fopenmp`. Fuerzas con `schedule(dynamic, chunk)`, árbol con `omp task` (un subárbol por tarea) y radix sort en paralelo. El resultado es idéntico bit a bit con cualquier número de hilos. |
| Python | Fuerzas por grupos de 16 partículas con listas de interacción vectorizadas en NumPy. El árbol llega a los trabajadores en `shared_memory`, y el reparto es dinámico con un contador compartido protegido por un candado. |
| MPI | Caja global con `MPI_Allreduce`. La curva de Morton se parte en P tramos de igual **costo**, y cada partícula viaja a su dueño con `MPI_Alltoallv`. Cada proceso recibe de los demás solo las celdas y partículas que necesita (Locally Essential Tree), también con `MPI_Alltoallv`. |
| CUDA | Claves y `thrust::sort_by_key` en la GPU, árbol construido nivel por nivel y un hilo por partícula en orden Morton, para que los hilos de un warp recorran caminos parecidos. Tiempos por fase con `cudaEvent`. |

Las decisiones de diseño y sus mediciones están en el informe.

## Estructura del repositorio

```
data/        generador de distribuciones y lectura/escritura del formato común
reference/   suma directa O(N²), verificación de fuerzas (mediana, p99, máx.) y energía
c_common/    C compartido: lectura, parámetros, Morton + radix sort, octree, recorrido, leapfrog
secuencial/  programa bh_secuencial (main.c) y Makefile
openmp/      Makefile que compila el mismo main.c con -fopenmp -> bh_openmp
python_mp/   versión Python: Morton, octree, fuerzas, simulación, multiprocessing
mpi/         particion.c (caja y partición), let.c (Locally Essential Tree), main.c -> bh_mpi
cuda/        bh_cuda.cu, Makefile y cuaderno de Colab (ver cuda/README.md)
tests/       pruebas de Python (pytest) y de C (tests/c/)
benchmarks/  scripts de verificación y medición; resultados CSV en benchmarks/resultados/
informe/     informe técnico en LaTeX con gráficas en pgfplots
```

## Requisitos

- **Windows o WSL:** Python 3.12 con NumPy y pytest.
  ```
  python -m pip install numpy pytest
  ```
- **WSL Ubuntu**, para C, OpenMP y MPI. Los scripts de verificación también usan
  `python3` con NumPy dentro de WSL.
  ```
  sudo apt install build-essential openmpi-bin libopenmpi-dev python3-numpy
  ```
- **Google Colab** con GPU T4, para CUDA.
- **LaTeX** con pgfplots (por ejemplo Overleaf), para compilar el informe.

## Inicio rápido

Desde la raíz del proyecto, dentro de WSL:

```bash
python3 -m data.generador --dist plummer --n 20000            # -> data/generated/plummer_20000.txt
make -C secuencial && make -C openmp && make -C mpi            # compila las tres versiones en C
./secuencial/bh_secuencial data/generated/plummer_20000.txt --pasos 10
./openmp/bh_openmp         data/generated/plummer_20000.txt --pasos 10 --hilos 8
mpirun -np 8 ./mpi/bh_mpi  data/generated/plummer_20000.txt --pasos 10
```

La versión Python se corre en Windows (PowerShell), desde la raíz:

```
python -m python_mp.bh_mp data/generated/plummer_20000.txt --pasos 10 --procesos 8
```

Cada programa imprime los tiempos por fase. Con `--final archivo.txt` escribe el
estado final en el orden del archivo de entrada, así que los resultados de las
versiones se pueden comparar entre sí.

## Cada versión

Todos los comandos se ejecutan desde la carpeta raíz del proyecto, salvo los que
empiezan con `cd`.

### Generar partículas

```
python -m data.generador --dist uniforme --n 20000
python -m data.generador --dist dos_cumulos --n 200000 --semilla 7
python -m data.generador --dist concentrado --n 50000 --salida mi_archivo.txt
```

Distribuciones: `uniforme` (para desarrollo), `dos_cumulos`, `concentrado` y
`plummer`. Las tres últimas desbalancean el trabajo, como la distribución de la
demo. Por defecto el archivo queda en `data/generated/<dist>_<n>.txt`. Esa
carpeta no se sube al repositorio, porque con la misma semilla se regenera
igual.

### Suma directa y verificación (`reference/`)

```
python -m reference.directa data/generated/uniforme_5000.txt --salida acc_directa.txt
python -m reference.verificar data/generated/uniforme_5000.txt acc_version.txt --tol-p99 0.01
python -m reference.verificar particulas.txt acc_paralela.txt --referencia acc_secuencial.txt
```

`verificar` reporta el error relativo mediano, el percentil 99 y el máximo de
las partículas, frente a la suma directa o frente a otro archivo (con
`--referencia`). Termina con código 1 si el p99 supera `--tol-p99`.

### Secuencial en C (`secuencial/`, dentro de WSL)

```
cd secuencial
make            # compila bh_secuencial
make test       # pruebas de Morton, octree, fuerzas y leapfrog/energía
./bh_secuencial ../data/generated/uniforme_20000.txt --theta 0.5 --eps 0.01
```

Simulación de 100 pasos midiendo la energía cada 10:

```
./bh_secuencial ../data/generated/plummer_5000.txt --pasos 100 --dt 0.001 --energia 10 --final final.txt
```

Opciones de los programas. Las de física y salida son las mismas en C y en
Python:

| Opción | Significado | Defecto |
| --- | --- | --- |
| `--theta T` | criterio de apertura | 0.5 |
| `--eps E` | suavizado gravitacional | 0.01 |
| `--dt D` | paso de tiempo | 0.001 |
| `--pasos P` | pasos de leapfrog (0 = solo fuerzas iniciales) | 0 |
| `--energia K` | mide la energía exacta cada K pasos; es O(N²), usar con N pequeño | 0 |
| `--salida A` | escribe las aceleraciones iniciales (N × 3) | |
| `--final A` | escribe el estado final (N × 7, en el orden del archivo) | |
| `--prof-max P` | profundidad máxima del octree, 1 a 21 | 21 |
| `--hilos H`, `--schedule S`, `--chunk C` | solo OpenMP | 1, dynamic, 64 |
| `--bloque B` | solo CUDA: hilos por bloque, 32 a 1024 | 256 |
| `--procesos`, `--estrategia`, `--reparto` | solo Python multiprocessing | 4, compartida, dinamico |

**Sobre el paso de tiempo.** En una región densa, la oscilación más rápida tiene
frecuencia ω ≈ √(M/ε³), y leapfrog solo es estable si ω·dt < 2. Con la
distribución `concentrado` (ε = 0.01) eso da dt < 0.002. Para un error de energía
menor al 1 % hace falta dt ≤ 0.0005. Ver `bash benchmarks/energia_dt.sh`.

### C + OpenMP (`openmp/`, dentro de WSL)

La versión OpenMP compila **el mismo código** que la secuencial
(`secuencial/main.c` y `c_common/`) con `-fopenmp`, que activa los `#pragma omp`.
Sin esa bandera, el compilador ignora los pragmas, y así la versión secuencial
sigue siendo la referencia.

```
cd openmp
make            # compila bh_openmp
make test       # las mismas pruebas de C, con 4 hilos
./bh_openmp ../data/generated/plummer_200000.txt --hilos 8 --schedule dynamic --chunk 64
```

Construcción paralela del octree con `omp task`. La parte de arriba del árbol se
divide en forma secuencial hasta tramos de a lo sumo `UMBRAL_SUBARBOL` (1024)
partículas. Luego:

1. Una tarea por tramo cuenta los nodos de su subárbol.
2. Una suma de prefijos le da a cada subárbol su rango en el arreglo global.
3. Otra tarea por tramo construye el subárbol directamente en ese rango, sin copias.
4. Al final se calculan las masas de los nodos de arriba.

El árbol resultante es idéntico, en forma y valores, al de la construcción
recursiva secuencial.

### Python con NumPy (`python_mp/`)

Solo NumPy (sin Numba), sin ciclos de Python por partícula:

- `morton.py`: claves Morton iguales a las de C (`np.argsort` estable).
- `octree.py`: el mismo árbol plano que C, construido **nivel por nivel**. En el
  nivel L, una celda empieza donde cambian los primeros 3·L bits de la clave.
- `fuerzas.py`: **recorrido por grupos**. Las partículas se juntan en grupos de
  `TAM_GRUPO` (16) consecutivas en orden Morton. Cada grupo recorre el árbol una
  vez, con el criterio de apertura medido desde la caja del grupo, y arma su
  lista de interacción. Esa lista se evalúa contra todo el grupo con operaciones
  de arreglos, en tramos de `FUENTES_POR_TRAMO` (512) fuentes, para que los
  temporales quepan en caché.
- `simulacion.py`: las mismas fases que `c_common/simulacion.c`. Recibe la
  función que calcula las aceleraciones, así que la versión con multiprocessing
  solo cambia esa función.
- `bh.py`: el programa en un proceso, con las mismas opciones y la misma salida
  que `bh_secuencial`.

```
python -m python_mp.bh data/generated/plummer_2000.txt --pasos 20 --energia 10 --final final.txt
```

### Python con multiprocessing (`python_mp/paralelo.py`, `bh_mp.py`)

Por el GIL se usan procesos y no hilos. Los trabajadores se crean una sola vez y
calculan las fuerzas de bloques de grupos. La opción `--estrategia` elige cómo
recibe cada trabajador el árbol:

- `compartida` (por defecto): el proceso principal copia el árbol a
  `shared_memory`, y los trabajadores leen vistas NumPy sobre esos bloques, sin
  copiarlo.
- `local`: se comparten las partículas, y cada trabajador reconstruye el árbol.
- `pipe`: el árbol se serializa con `pickle` y se envía por un Pipe.

La opción `--reparto` elige `dinamico` (un contador compartido con candado,
bloques de `--bloque` grupos) o `estatico` (un tramo fijo por trabajador). Con
cualquier número de procesos, el resultado es idéntico bit a bit al de un
proceso.

```
python -m python_mp.bh_mp data/generated/plummer_200000.txt --procesos 8
```

### MPI (`mpi/`, dentro de WSL)

```
cd mpi
make            # compila bh_mpi, test_particion y test_let
make test       # pruebas de partición y LET con 1, 2, 3, 4 y 8 procesos
mpirun -np 8 ./bh_mpi ../data/generated/plummer_200000.txt --pasos 3
```

Con más procesos que núcleos, `mpirun` necesita `--oversubscribe`. El programa
tiene las mismas opciones que `bh_secuencial`. Los tiempos que imprime son los
del proceso más lento en cada fase: partición, árbol, LET, fuerzas y mover.

- **`particion.c`**: caja global con `MPI_Allreduce` (MIN y MAX). Luego busca P − 1
  separadores sobre la curva de Morton, de modo que cada tramo tenga 1/P del
  costo total. Cada separador se encuentra por bisección: en cada una de las 64
  rondas, cada proceso suma el costo de sus partículas por debajo del candidato,
  y un `MPI_Allreduce` junta las sumas. Al final, cada partícula viaja a su dueño
  con `MPI_Alltoallv`.
- **`let.c`**: con un `MPI_Allgather` cada proceso conoce la caja de los demás.
  Para cada proceso q, recorre su propio árbol y decide qué enviarle:
  - una celda completa (su masa y su centro de masa), si q puede aproximarla con θ;
  - las partículas de la celda, si q necesita abrirla.

  Todo viaja en un solo `MPI_Alltoallv`. Después, cada proceso arma un árbol con
  sus partículas más lo recibido y lo recorre con el mismo código de la
  secuencial.
- **`main.c`**: lectura en el proceso 0, primer reparto y leapfrog. En cada paso
  se reparticiona con el costo medido en el paso anterior.

### CUDA (`cuda/`, en Google Colab)

Todo el código está en `cuda/bh_cuda.cu`. Acepta las mismas opciones que
`bh_secuencial`, más `--bloque`. Cómo subirlo a Colab y correr el cuaderno
`cuda/bh_cuda_colab.ipynb` está explicado en [`cuda/README.md`](cuda/README.md).
En resumen, primero se empaqueta el código en el computador:

```
git archive -o proyecto_cuda.zip HEAD c_common cuda data reference secuencial benchmarks
```

Luego, en Colab: subir el cuaderno, elegir la GPU T4, ejecutar todas las celdas y
subir `proyecto_cuda.zip` cuando lo pida. El cuaderno compila, verifica contra la
suma directa y la secuencial, pasa `compute-sanitizer` (memcheck y racecheck) y
corre `benchmarks/escalado_cuda.sh`.

## Verificación

Cada versión se considera correcta si:

1. Con θ = 0 reproduce la suma directa.
2. Con θ = 0.5 el error relativo de fuerza frente a la suma directa es pequeño
   (se reportan la mediana, el percentil 99 y el máximo).
3. La energía total se conserva durante la simulación.
4. Da el mismo resultado con 1, 2, 4 y 8 hilos o procesos.

Cómo comprobarlo. Los scripts `.sh` se corren dentro de WSL, desde la raíz, con
las versiones ya compiladas:

| Qué | Comando | Resultado |
| --- | --- | --- |
| Pruebas de Python | `python -m pytest -v` | Morton, octree, fuerzas, simulación y multiprocessing |
| Pruebas de C | `make -C secuencial test` y `make -C openmp test` | las mismas pruebas, en secuencial y con 4 hilos |
| Pruebas de MPI | `make -C mpi test` | partición y LET con 1 a 8 procesos |
| Secuencial vs. suma directa | `bash benchmarks/barrido_theta.sh` | θ de 0 a 1.0 en 4 distribuciones → `verificacion_secuencial.csv` |
| Energía vs. dt | `bash benchmarks/energia_dt.sh` | → `energia_secuencial.csv` |
| OpenMP con 1 a 8 hilos | `bash benchmarks/verificar_hilos.sh` | idéntico bit a bit a la secuencial |
| MPI con 1 a 8 procesos | `bash benchmarks/verificar_mpi.sh` | θ = 0 vs. suma directa, θ = 0.5 vs. secuencial, y energía |
| CUDA | el cuaderno de Colab | verificación y `compute-sanitizer` |

## Reproducir las mediciones

Todas usan N = 200 000 y 3 repeticiones, y escriben un CSV en
`benchmarks/resultados/`. Los scripts de C copian los datos a `/tmp`, porque leer
desde `/mnt/c` es varias veces más lento. Conviene cerrar los programas pesados
antes de medir.

| Script | Qué mide | CSV |
| --- | --- | --- |
| `bash benchmarks/escalado_openmp.sh` | OpenMP con 1 a 16 hilos, por fase | `escalado_openmp.csv` |
| `bash benchmarks/schedule_openmp.sh` | static en bloques vs. static cíclico vs. dynamic | `schedule_openmp.csv` |
| `bash benchmarks/sobresuscripcion_openmp.sh` | OpenMP con 8 a 64 hilos | `sobresuscripcion_openmp.csv` |
| `python -m benchmarks.fuerzas_python` | tamaño de grupo y de lote en Python | `fuerzas_python.csv` |
| `python -m benchmarks.escalado_python` | Python con 1 a 16 procesos y las 3 estrategias | `escalado_python.csv` |
| `bash benchmarks/escalado_mpi.sh` | MPI con 1 a 16 procesos, por fase | `escalado_mpi.csv` |
| `bash benchmarks/escalado_cuda.sh` (en Colab) | CUDA por fase con bloques de 64 a 512 hilos | `escalado_cuda.csv` |

Sobresuscripción de Python (8 a 48 procesos):

```
python -m benchmarks.escalado_python --dist uniforme,plummer,concentrado --procesos 8,16,24,32,48 --estrategias compartida --sin-base --csv benchmarks/resultados/sobresuscripcion_python.csv
```

Sobresuscripción de MPI (16 a 64 procesos):

```
PROCESOS="16 24 32 48 64" CSV=benchmarks/resultados/sobresuscripcion_mpi.csv SIN_BASE=1 bash benchmarks/escalado_mpi.sh
```

Los scripts aceptan variables de entorno para cambiar N, las distribuciones o las
repeticiones, por ejemplo `N=50000 REPETICIONES=1 bash benchmarks/escalado_mpi.sh`.
Cada script explica sus opciones en sus primeras líneas.

## Informe

`informe/informe.tex` es el informe técnico. Sus gráficas se dibujan con
pgfplots a partir de los números de los CSV. Para compilarlo:

```
cd informe
latexmk -pdf informe.tex      # o pdflatex dos veces
```

También se puede subir la carpeta `informe/` a Overleaf.

## Problemas comunes

- **MPI dice que no hay suficientes slots:** agregar `--oversubscribe` a
  `mpirun` cuando hay más procesos que núcleos.
- **Python con 48 procesos se queda sin memoria en Windows:** cada trabajador
  carga NumPy, y su biblioteca BLAS reserva memoria por hilo.
  `python_mp/paralelo.py` ya fija `OPENBLAS_NUM_THREADS=1` antes de crear los
  trabajadores. Un programa nuevo con muchos procesos debe hacer lo mismo.
- **Los tiempos de C salen mucho más lentos de lo esperado:** leer los datos
  desde `/mnt/c` es lento; copiarlos primero a `/tmp`.
- **Un script `.sh` falla con `$'\r'`:** el archivo tiene finales de línea de
  Windows. El repositorio fuerza LF con `.gitattributes`; si un editor los
  cambió, convertirlo con `dos2unix`.
- **Python multiprocessing en WSL imprime `KeyError: '/psm_...'` al terminar:** son
  avisos del `resource_tracker` de Python en Linux sobre la memoria compartida;
  el resultado es correcto. Las mediciones de Python se hicieron en Windows.
- **La energía diverge en la distribución `concentrado`:** el dt es muy grande
  para esa densidad (ver la nota sobre el paso de tiempo); usar `--dt 0.0005`.
