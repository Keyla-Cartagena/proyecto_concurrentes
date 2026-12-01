# Versión CUDA

Código: `bh_cuda.cu` (un solo archivo, con las cuatro fases separadas por secciones).
Cuaderno de Colab: `bh_cuda_colab.ipynb` (se entrega ya ejecutado).

## Compilar y correr en un equipo con GPU NVIDIA

```bash
cd cuda && make            # o make ARQ=-arch=sm_75 para la T4 de Colab
./bh_cuda ../data/generated/plummer_5000.txt --pasos 10 --bloque 256
```

Acepta las mismas opciones que `bh_secuencial`, más `--bloque B` (hilos por
bloque en el recorrido, 32 a 1024).

## Correr en Colab

El repositorio es privado, así que el código se sube como un zip. En la raíz del
proyecto (PowerShell o WSL):

```bash
git archive -o proyecto_cuda.zip HEAD c_common cuda data reference secuencial benchmarks
```

Luego, en Colab: abrir `cuda/bh_cuda_colab.ipynb` (Archivo → Subir cuaderno),
elegir el entorno con GPU T4, ejecutar todas las celdas y subir
`proyecto_cuda.zip` cuando la primera celda lo pida.
