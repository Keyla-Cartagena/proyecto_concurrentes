#!/bin/bash
# Escalado de la versión OpenMP: tiempo de cada fase de UNA evaluación de
# fuerzas con 1, 2, 4, 8 y 16 hilos, schedule static y dynamic, y 3
# repeticiones por configuración. Resultado en CSV.
#
# Uso (dentro de WSL, desde la raíz, con openmp/bh_openmp compilado):
#   bash benchmarks/escalado_openmp.sh
set -e

N=${N:-200000}
HILOS=${HILOS:-"1 2 4 8 16"}
DISTS=${DISTS:-"uniforme plummer concentrado"}
SCHEDULES=${SCHEDULES:-"static dynamic"}
REPETICIONES=${REPETICIONES:-3}
CHUNK=${CHUNK:-64}
TMP=/tmp/escalado_openmp   # disco de Linux: leer desde /mnt/c es varias veces más lento
CSV=benchmarks/resultados/escalado_openmp.csv

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,hilos,schedule,chunk,repeticion,t_orden,t_arbol,t_fuerzas" > "$CSV"

# Extrae los tiempos por fase de la salida del programa y escribe una fila del CSV
fila() {
    awk -F': ' -v d="$1" -v n="$N" -v h="$2" -v s="$3" -v c="$CHUNK" -v r="$4" '
        /tiempo claves Morton/      {split($2, a, " "); orden = a[1]}
        /construcción del octree/   {split($2, a, " "); arbol = a[1]}
        /recorrido \(fuerzas\)/     {split($2, a, " "); fuerzas = a[1]}
        END {printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n", d, n, h, s, c, r, orden, arbol, fuerzas}'
}

for dist in $DISTS; do
    datos=$TMP/${dist}_${N}.txt
    [ -f "$datos" ] || python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    # Base del speedup: la versión secuencial (sin OpenMP, árbol recursivo)
    for rep in $(seq 1 "$REPETICIONES"); do
        ./secuencial/bh_secuencial "$datos" | fila "$dist" 1 secuencial "$rep" | tee -a "$CSV"
    done
    for schedule in $SCHEDULES; do
        for hilos in $HILOS; do
            for rep in $(seq 1 "$REPETICIONES"); do
                ./openmp/bh_openmp "$datos" --hilos "$hilos" --schedule "$schedule" --chunk "$CHUNK" \
                    | fila "$dist" "$hilos" "$schedule" "$rep" | tee -a "$CSV"
            done
        done
    done
done

echo "resultados -> $CSV"
