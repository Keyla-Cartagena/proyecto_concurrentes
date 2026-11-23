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
make test       # pruebas de lectura, claves Morton y ordenamiento
./bh_secuencial ../data/generated/uniforme_20000.txt --theta 0.5 --eps 0.01
```

Opciones: `--theta`, `--eps`, `--dt`, `--pasos`, `--hilos`, `--chunk`,
`--prof-max` (profundidad máxima del octree, 1 a 21), `--salida`.
Para medir tiempos, copiar los archivos de datos al disco de Linux (por ejemplo
`/tmp`): leer desde `/mnt/c` es varias veces más lento.

Verificación contra la suma directa para θ = 0, 0.3, 0.5, 0.7 y 1.0 en las 4
distribuciones (desde la raíz, dentro de WSL; necesita `python3` con NumPy):

```
bash benchmarks/barrido_theta.sh
```

El resultado queda en `benchmarks/resultados/verificacion_secuencial.csv`.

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
