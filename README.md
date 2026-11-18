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

Las instrucciones de cada versión se agregan a medida que se implementan.

## Verificación

Cada versión se considera correcta si:

1. Con θ = 0 reproduce la suma directa.
2. Con θ = 0.5 el error relativo de fuerza frente a la suma directa es pequeño
   (se reportan mediana, percentil 99 y máximo).
3. La energía total se conserva durante la simulación.
4. Da el mismo resultado con 1, 2, 4 y 8 procesos o hilos.
