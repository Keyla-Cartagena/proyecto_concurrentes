#!/bin/bash
# Tiempos de la versión CUDA por fase (tiempo de GPU con cudaEvent), con
# varios tamaños de bloque, y de la secuencial en la MISMA máquina como base.
# Cada corrida hace PASOS pasos de leapfrog; se reporta el promedio por paso.
#
# Uso (en Colab o en un equipo con GPU, desde la raíz, con cuda/ y
# secuencial/ compilados):
#   bash benchmarks/escalado_cuda.sh
set -e

N=${N:-200000}
BLOQUES=${BLOQUES:-"64 128 256 512"}
DISTS=${DISTS:-"uniforme plummer concentrado"}
REPETICIONES=${REPETICIONES:-3}
PASOS=${PASOS:-3}
TMP=${TMP:-/tmp/escalado_cuda}
CSV=${CSV:-benchmarks/resultados/escalado_cuda.csv}

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,version,bloque,repeticion,pasos,t_paso,t_orden,t_arbol,t_fuerzas,t_mover" > "$CSV"

# Las dos versiones imprimen las mismas líneas al final de los pasos
fila() {
    awk -v d="$1" -v n="$N" -v v="$2" -v b="$3" -v r="$4" -v k="$PASOS" '
        /tiempo total de los pasos/ {t = $6}
        /orden Morton .* árbol/     {orden = $3; arbol = $7; fuerzas = $11; mover = $15}
        END {printf "%s,%s,%s,%s,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f\n", d, n, v, b, r, k, t / k, orden / k, arbol / k, fuerzas / k, mover / k}'
}

for dist in $DISTS; do
    datos=$TMP/${dist}_${N}.txt
    [ -f "$datos" ] || python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    for rep in $(seq 1 "$REPETICIONES"); do
        ./secuencial/bh_secuencial "$datos" --pasos "$PASOS" | fila "$dist" secuencial 0 "$rep" | tee -a "$CSV"
    done
    for b in $BLOQUES; do
        for rep in $(seq 1 "$REPETICIONES"); do
            ./cuda/bh_cuda "$datos" --pasos "$PASOS" --bloque "$b" | fila "$dist" cuda "$b" "$rep" | tee -a "$CSV"
        done
    done
done

echo "resultados -> $CSV"
