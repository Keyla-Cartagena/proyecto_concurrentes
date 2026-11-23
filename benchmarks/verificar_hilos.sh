#!/bin/bash
# Verifica que la versión OpenMP da EXACTAMENTE el mismo resultado que la
# secuencial con 1, 2, 4 y 8 hilos (aceleraciones iniciales y estado final
# después de varios pasos), con los tres tipos de schedule.
#
# Uso (dentro de WSL, desde la raíz, con ambas versiones compiladas):
#   bash benchmarks/verificar_hilos.sh
set -e

N=${N:-20000}
PASOS=${PASOS:-10}
TMP=/tmp/verificar_hilos
mkdir -p "$TMP"
fallas=0

for dist in uniforme plummer; do
    datos=$TMP/${dist}_${N}.txt
    python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    ./secuencial/bh_secuencial "$datos" --pasos "$PASOS" --salida "$TMP/acc_sec.txt" --final "$TMP/final_sec.txt" > /dev/null

    for schedule in static dynamic guided; do
        for hilos in 1 2 4 8; do
            ./openmp/bh_openmp "$datos" --pasos "$PASOS" --hilos "$hilos" --schedule "$schedule" \
                --salida "$TMP/acc_omp.txt" --final "$TMP/final_omp.txt" > /dev/null
            if cmp -s "$TMP/acc_sec.txt" "$TMP/acc_omp.txt" && cmp -s "$TMP/final_sec.txt" "$TMP/final_omp.txt"; then
                echo "$dist  schedule=$schedule  hilos=$hilos  idéntico a la secuencial"
            else
                echo "$dist  schedule=$schedule  hilos=$hilos  DIFERENTE"
                fallas=$((fallas + 1))
            fi
        done
    done
done

if [ "$fallas" -eq 0 ]; then
    echo "OK: todas las corridas son idénticas bit a bit a la versión secuencial"
else
    echo "$fallas corridas difieren"
    exit 1
fi
