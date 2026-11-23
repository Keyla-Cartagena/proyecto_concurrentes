#!/bin/bash
# Compara tres formas de repartir las fuerzas entre 8 hilos (N = 200 000):
#   static, chunk N/8  -> un bloque contiguo por hilo (static "puro")
#   static, chunk 64   -> bloques de 64 repartidos por turnos (cíclico)
#   dynamic, chunk 64  -> cada hilo pide el siguiente bloque al terminar
#
# Uso (dentro de WSL, desde la raíz, con openmp/bh_openmp compilado):
#   bash benchmarks/schedule_openmp.sh
set -e

N=${N:-200000}
HILOS=${HILOS:-8}
TMP=/tmp/escalado_openmp
CSV=benchmarks/resultados/schedule_openmp.csv
BLOQUE=$((N / HILOS))

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,hilos,schedule,chunk,repeticion,t_fuerzas" > "$CSV"

for dist in uniforme plummer concentrado dos_cumulos; do
    datos=$TMP/${dist}_${N}.txt
    [ -f "$datos" ] || python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    for rep in 1 2 3; do
        for cfg in "static $BLOQUE" "static 64" "dynamic 64"; do
            set -- $cfg
            t=$(./openmp/bh_openmp "$datos" --hilos "$HILOS" --schedule "$1" --chunk "$2" \
                | grep "recorrido" | awk '{print $4}')
            echo "$dist,$N,$HILOS,$1,$2,$rep,$t" | tee -a "$CSV"
        done
    done
done

echo "resultados -> $CSV"
