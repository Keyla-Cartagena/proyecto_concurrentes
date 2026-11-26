#!/bin/bash
# Sobresuscripción: qué pasa al usar MÁS hilos que hilos lógicos (16 en el
# Ryzen 7 6800HS). Se comparan dos repartos de las fuerzas:
#   static, chunk N/hilos -> un bloque fijo por hilo: si el sistema operativo
#                            suspende un hilo para turnar, su bloque espera
#   dynamic, chunk 64     -> los hilos activos toman el trabajo pendiente
# Se mide el tiempo de cada fase de una evaluación completa, 3 repeticiones.
#
# Uso (dentro de WSL, desde la raíz, con openmp/bh_openmp compilado y sin
# otros programas pesados abiertos):
#   bash benchmarks/sobresuscripcion_openmp.sh
set -e

N=${N:-200000}
HILOS=${HILOS:-"8 16 24 32 48 64"}
DISTS=${DISTS:-"uniforme plummer concentrado"}
REPETICIONES=${REPETICIONES:-3}
TMP=/tmp/escalado_openmp
CSV=benchmarks/resultados/sobresuscripcion_openmp.csv

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,hilos,schedule,chunk,repeticion,t_orden,t_arbol,t_fuerzas" > "$CSV"

fila() {
    awk -F': ' -v d="$1" -v n="$N" -v h="$2" -v s="$3" -v c="$4" -v r="$5" '
        /tiempo claves Morton/      {split($2, a, " "); orden = a[1]}
        /construcción del octree/   {split($2, a, " "); arbol = a[1]}
        /recorrido \(fuerzas\)/     {split($2, a, " "); fuerzas = a[1]}
        END {printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n", d, n, h, s, c, r, orden, arbol, fuerzas}'
}

for dist in $DISTS; do
    datos=$TMP/${dist}_${N}.txt
    [ -f "$datos" ] || python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    for rep in $(seq 1 "$REPETICIONES"); do
        for hilos in $HILOS; do
            bloque=$(( (N + hilos - 1) / hilos ))
            ./openmp/bh_openmp "$datos" --hilos "$hilos" --schedule static --chunk "$bloque" \
                | fila "$dist" "$hilos" static "$bloque" "$rep" | tee -a "$CSV"
            ./openmp/bh_openmp "$datos" --hilos "$hilos" --schedule dynamic --chunk 64 \
                | fila "$dist" "$hilos" dynamic 64 "$rep" | tee -a "$CSV"
        done
    done
done

echo "resultados -> $CSV"
