#!/bin/bash
# Conservación de la energía: error relativo MÁXIMO y FINAL durante 0.1 unidades
# de tiempo, para varios dt y theta. La energía se mide en cada paso (O(N^2)),
# por eso se usa N pequeño. Tarda unos 15 minutos.
#
# Uso (dentro de WSL, desde la raíz del proyecto):
#   bash benchmarks/energia_dt.sh
set -e

PROGRAMA=${1:-./secuencial/bh_secuencial}
N=${N:-5000}
DISTS="concentrado plummer"
THETAS="0 0.5"
DTS="0.002 0.001 0.0005 0.00025"
TMP=/tmp/energia_dt
CSV=benchmarks/resultados/energia_secuencial.csv

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,theta,dt,pasos,error_maximo,error_final" > "$CSV"

for d in $DISTS; do
    python3 -m data.generador --dist "$d" --n "$N" --salida "$TMP/${d}_${N}.txt" > /dev/null
    for theta in $THETAS; do
        for dt in $DTS; do
            pasos=$(python3 -c "print(round(0.1 / $dt))")
            $PROGRAMA "$TMP/${d}_${N}.txt" --theta "$theta" --dt "$dt" --pasos "$pasos" --energia 1 \
                | grep "energia paso" \
                | awk -v d="$d" -v n="$N" -v t="$theta" -v dt="$dt" -v p="$pasos" \
                    '{e = $NF; if (e < 0) e = -e; if (e > m) m = e}
                     END {printf "%s,%s,%s,%s,%s,%.3e,%s\n", d, n, t, dt, p, m, $NF}' \
                | tee -a "$CSV"
        done
    done
done

echo "resultados -> $CSV"
