# Simulación de N cuerpos con Barnes-Hut

Proyecto final de computación concurrente y paralela. Simulación gravitacional de
N partículas con el algoritmo de Barnes-Hut, O(N log N), en cuatro versiones:

| Versión | Tecnología | Dónde se ejecuta |
| --- | --- | --- |
| `python_mp/` | Python + multiprocessing | Windows o WSL |
| `openmp/` | C + OpenMP | WSL Ubuntu |
| `mpi/` | C + OpenMPI | WSL Ubuntu |
| `cuda/` | CUDA (notebook) | Google Colab, GPU T4 |

## Modelo

- G = 1, suavizado gravitacional ε, integrador leapfrog (kick-drift-kick).
- Criterio de apertura: una celda de lado s a distancia d se aproxima por su
  centro de masa si s / d < θ.
- Archivo de entrada: N filas y 7 columnas `x y z vx vy vz m`.

## Requisitos

- Python 3.12, NumPy, pytest: `python -m pip install numpy pytest`
- WSL Ubuntu con compiladores y MPI:
  `sudo apt install build-essential openmpi-bin libopenmpi-dev`
- Cuenta de Google para Colab.

## Estructura

```
data/        generadores de distribuciones y archivos de partículas
reference/   suma directa O(N²), verificación de fuerzas y energía
c_common/    código C compartido: lectura, curva de Morton, octree, recorrido
openmp/      versión C + OpenMP
mpi/         versión MPI
python_mp/   versión Python multiprocessing
cuda/        notebook de CUDA para Colab
benchmarks/  scripts de medición, resultados CSV y gráficas
tests/       pruebas automáticas
```

## Cómo ejecutar

Todos los comandos se ejecutan desde la carpeta raíz del proyecto.

### Generar partículas

```
python -m data.generador --dist uniforme --n 20000
python -m data.generador --dist dos_cumulos --n 200000 --semilla 7
python -m data.generador --dist concentrado --n 50000 --salida mi_archivo.txt
```

Distribuciones: `uniforme` (desarrollo), `dos_cumulos`, `concentrado` y `plummer`
(las tres últimas desbalancean el trabajo, como la distribución de la demo).
Por defecto el archivo queda en `data/generated/<dist>_<n>.txt`, que no se sube
al repositorio porque se regenera igual con la misma semilla.

### Suma directa y verificación

```
python -m reference.directa data/generated/uniforme_5000.txt --salida acc_directa.txt
python -m reference.verificar data/generated/uniforme_5000.txt acc_version.txt --tol-p99 0.01
python -m reference.verificar particulas.txt acc_paralela.txt --referencia acc_secuencial.txt
```

`verificar` reporta el error relativo mediano, el percentil 99 y el máximo de
cada partícula frente a la suma directa (o frente a otro archivo con
`--referencia`), y termina con código 1 si el p99 supera `--tol-p99`.

### Barnes-Hut secuencial en C (dentro de WSL Ubuntu)

```
cd secuencial
make            # compila bh_secuencial
make test       # pruebas de Morton, octree, fuerzas y leapfrog/energía
./bh_secuencial ../data/generated/uniforme_20000.txt --theta 0.5 --eps 0.01
```

Opciones: `--theta`, `--eps`, `--dt`, `--pasos`, `--hilos`, `--chunk`,
`--prof-max` (profundidad máxima del octree, 1 a 21), `--salida` (aceleraciones
iniciales, N × 3), `--final` (estado final, N × 7, en el orden del archivo) y
`--energia K` (mide la energía exacta cada K pasos; es O(N²), usar con N pequeño).

Simulación de 100 pasos midiendo la energía cada 10:

```
./bh_secuencial ../data/generated/plummer_5000.txt --pasos 100 --dt 0.001 --energia 10 --final final.txt
```

Sobre el paso de tiempo: en una región densa la oscilación más rápida tiene
frecuencia ω ≈ √(M/ε³), y leapfrog solo es estable si ω·dt < 2. Con la
distribución `concentrado` (ε = 0.01) eso da dt < 0.002; para un error de energía
menor al 1 % hace falta dt ≤ 0.0005. La medición completa (error máximo y final
para varios dt y θ) se repite con `bash benchmarks/energia_dt.sh` y queda en
`benchmarks/resultados/energia_secuencial.csv`.
Para medir tiempos, copiar los archivos de datos al disco de Linux (por ejemplo
`/tmp`): leer desde `/mnt/c` es varias veces más lento.

Verificación contra la suma directa para θ = 0, 0.3, 0.5, 0.7 y 1.0 en las 4
distribuciones (desde la raíz, dentro de WSL; necesita `python3` con NumPy):

```
bash benchmarks/barrido_theta.sh
```

El resultado queda en `benchmarks/resultados/verificacion_secuencial.csv`.

### C + OpenMP (dentro de WSL Ubuntu)

La versión OpenMP compila **el mismo código** que la secuencial (`secuencial/main.c`
y `c_common/`) con `-fopenmp`, que activa los `#pragma omp` de los ciclos.

```
cd openmp
make            # compila bh_openmp
make test       # las mismas pruebas de C, con 4 hilos
./bh_openmp ../data/generated/plummer_200000.txt --hilos 8 --schedule dynamic --chunk 64
```

`--schedule` (`static`, `dynamic` o `guided`) y `--chunk` eligen el reparto de
las fuerzas sin recompilar.

El octree se construye en paralelo con `omp task`: la parte de arriba del árbol
se parte en forma secuencial hasta tramos de a lo sumo `UMBRAL_SUBARBOL` (1024)
partículas; una task por tramo cuenta los nodos de su subárbol; una suma de
prefijos le da a cada subárbol su rango en el arreglo global; y otra task por
tramo lo construye directamente en ese rango (sin copias). Al final se calculan
las masas de los nodos de arriba. El árbol resultante es idéntico (forma y
valores) al de la construcción recursiva secuencial. Desde la raíz:

```
bash benchmarks/verificar_hilos.sh     # 1, 2, 4 y 8 hilos: idéntico bit a bit a la secuencial
bash benchmarks/escalado_openmp.sh     # tiempos por fase con 1..16 hilos -> escalado_openmp.csv
bash benchmarks/schedule_openmp.sh     # static en bloques vs. static cíclico vs. dynamic
```

### Python con NumPy (`python_mp/`)

Solo NumPy, sin ciclos de Python por partícula:

- `morton.py`: claves Morton iguales a las de C (`np.argsort` estable).
- `octree.py`: el mismo árbol plano que C, construido **nivel por nivel**: en el
  nivel L, una celda empieza donde cambian los primeros 3·L bits de la clave.
- `fuerzas.py`: **recorrido por grupos**. Las partículas se juntan de a
  `TAM_GRUPO` (16) consecutivas en orden Morton; cada grupo recorre el árbol una
  vez (criterio de apertura con la distancia a la caja del grupo) y arma su lista
  de interacción, que se evalúa contra todo el grupo con operaciones de arreglos.
  Los grupos se recorren de a `GRUPOS_POR_LOTE` (8) y se evalúan uno a uno, en
  tramos de `FUENTES_POR_TRAMO` (512) fuentes, para que los arreglos temporales
  quepan en caché. Se puede pedir un rango de grupos: así se reparte el trabajo
  entre procesos.
- `simulacion.py`: las mismas fases que `c_common/simulacion.c` (orden, árbol,
  fuerzas, leapfrog KDK). Recibe la función que calcula las aceleraciones, así
  que la versión con multiprocessing solo cambia esa función.
- `bh.py`: el programa, con las mismas opciones y la misma salida que `bh_secuencial`.

```
python -m python_mp.bh data/generated/plummer_2000.txt --pasos 20 --energia 10 --final final.txt
python -m benchmarks.fuerzas_python     # tiempos por tamaño de grupo y lote -> fuerzas_python.csv
```

Con θ = 0 el estado final después de 20 pasos coincide con el de `bh_secuencial`
hasta el redondeo (diferencia máxima de 7·10⁻¹⁴ en velocidad).

### Python con multiprocessing (`python_mp/paralelo.py`, `bh_mp.py`)

Por el GIL se usan procesos. Los trabajadores se crean una vez y calculan las
fuerzas de bloques de grupos. Cómo recibe cada uno el árbol (`--estrategia`):

- `compartida` (por defecto): el principal copia el árbol a `shared_memory` y los
  trabajadores leen vistas NumPy sobre esos bloques, sin copiarlo.
- `local`: se comparten las partículas; cada trabajador reconstruye el árbol.
- `pipe`: el árbol se serializa con `pickle` y se envía por un Pipe.

Reparto (`--reparto`): `dinamico` (contador compartido con candado, bloques de
`--bloque` grupos) o `estatico` (un tramo fijo por trabajador). Con cualquier
número de procesos el resultado es idéntico bit a bit al de un proceso.

```
python -m python_mp.bh_mp data/generated/plummer_200000.txt --procesos 8
python -m benchmarks.escalado_python    # 1..16 procesos, 3 estrategias -> escalado_python.csv
```

### Pruebas

```
python -m pytest -v     # Python (Windows o WSL)
```

Las instrucciones de cada versión paralela se agregan a medida que se implementan.

## Verificación

Cada versión se considera correcta si:

1. Con θ = 0 reproduce la suma directa.
2. Con θ = 0.5 el error relativo de fuerza frente a la suma directa es pequeño
   (se reportan mediana, percentil 99 y máximo).
3. La energía total se conserva durante la simulación.
4. Da el mismo resultado con 1, 2, 4 y 8 procesos o hilos.
