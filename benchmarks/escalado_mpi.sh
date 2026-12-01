#!/bin/bash
# Escalado de la versión MPI: tiempo por paso de leapfrog con P procesos,
# separado por fase, 3 repeticiones por configuración. Resultado en CSV.
#
# Se mide el PASO y no la primera evaluación: la primera partición todavía no
# conoce el costo de cada partícula (todas pesan 1); desde el primer paso se
# reparte con el costo medido. Cada corrida hace PASOS pasos y se reporta el
# promedio por paso. La base del speedup es la secuencial con los mismos pasos.
#
# Uso (dentro de WSL, desde la raíz, con secuencial/ y mpi/ compilados):
#   bash benchmarks/escalado_mpi.sh
#   PROCESOS="16 24 32 48 64" CSV=benchmarks/resultados/sobresuscripcion_mpi.csv SIN_BASE=1 \
#       bash benchmarks/escalado_mpi.sh
set -e

N=${N:-200000}
PROCESOS=${PROCESOS:-"1 2 4 8 16"}
DISTS=${DISTS:-"uniforme plummer concentrado"}
REPETICIONES=${REPETICIONES:-3}
PASOS=${PASOS:-3}
TMP=/tmp/escalado_mpi   # disco de Linux: leer desde /mnt/c es varias veces más lento
CSV=${CSV:-benchmarks/resultados/escalado_mpi.csv}
MPIRUN="mpirun --oversubscribe"

mkdir -p "$TMP" benchmarks/resultados
echo "distribucion,n,version,procesos,repeticion,pasos,t_paso,t_particion,t_arbol,t_let,t_fuerzas,t_mover,cuerpos_remotos" > "$CSV"

# Fila del CSV a partir de la salida de bh_secuencial (tiempos de los pasos)
fila_secuencial() {
    awk -v d="$1" -v n="$N" -v r="$2" -v k="$PASOS" '
        /tiempo total de los pasos/ {t = $6}
        /orden Morton .* árbol/     {orden = $3; arbol = $7; fuerzas = $11; mover = $15}
        END {printf "%s,%s,secuencial,1,%s,%s,%.4f,%.4f,%.4f,0,%.4f,%.4f,0\n", d, n, r, k, t / k, orden / k, arbol / k, fuerzas / k, mover / k}'
}

# Fila del CSV a partir de la salida de bh_mpi (bloque "pasos", máximo entre procesos)
fila_mpi() {
    awk -v d="$1" -v n="$N" -v p="$2" -v r="$3" -v k="$PASOS" '
        /tiempo total de los pasos/ {t = $6}
        /^pasos \(máximo/           {en_pasos = 1}
        en_pasos && /partición .* LET/ {par = $2; arb = $7; let = $11; fue = $15; mov = $19}
        en_pasos && /cuerpos remotos/  {cuerpos = $NF}
        END {printf "%s,%s,mpi,%s,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.0f\n", d, n, p, r, k, t / k, par / k, arb / k, let / k, fue / k, mov / k, cuerpos / k}'
}

for dist in $DISTS; do
    datos=$TMP/${dist}_${N}.txt
    [ -f "$datos" ] || python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    if [ -z "$SIN_BASE" ]; then
        for rep in $(seq 1 "$REPETICIONES"); do
            ./secuencial/bh_secuencial "$datos" --pasos "$PASOS" | fila_secuencial "$dist" "$rep" | tee -a "$CSV"
        done
    fi
    for p in $PROCESOS; do
        for rep in $(seq 1 "$REPETICIONES"); do
            $MPIRUN -np "$p" ./mpi/bh_mpi "$datos" --pasos "$PASOS" 2> /dev/null | fila_mpi "$dist" "$p" "$rep" | tee -a "$CSV"
        done
    done
done

echo "resultados -> $CSV"
