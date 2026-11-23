#!/bin/bash
# Verificación de correctitud: compara Barnes-Hut contra la suma directa para
# varios valores de theta y varias distribuciones, y guarda un CSV.
#
# Uso (dentro de WSL, desde la raíz del proyecto):
#   bash benchmarks/barrido_theta.sh                        # versión secuencial
#   bash benchmarks/barrido_theta.sh "./openmp/bh_openmp --hilos 4" openmp
#
# Argumentos opcionales:
#   1) comando del programa (sin el archivo ni --theta/--salida)
#   2) nombre de la versión, para el CSV
set -e

PROGRAMA=${1:-./secuencial/bh_secuencial}
VERSION=${2:-secuencial}
N=${N:-5000}
EPS=0.01
THETAS="0 0.3 0.5 0.7 1.0"
DISTS="uniforme dos_cumulos concentrado plummer"
TMP=/tmp/barrido_theta
CSV=benchmarks/resultados/verificacion_${VERSION}.csv

mkdir -p "$TMP" benchmarks/resultados
rm -f "$CSV"

for dist in $DISTS; do
    particulas=$TMP/${dist}_${N}.txt
    referencia=$TMP/${dist}_${N}_directa.txt
    python3 -m data.generador --dist "$dist" --n "$N" --salida "$particulas" > /dev/null
    python3 -m reference.directa "$particulas" --eps $EPS --salida "$referencia" > /dev/null

    for theta in $THETAS; do
        salida=$TMP/${dist}_${N}_theta${theta}.txt
        $PROGRAMA "$particulas" --theta "$theta" --eps $EPS --salida "$salida" > /dev/null
        echo "== $VERSION  $dist  N=$N  theta=$theta"
        python3 -m reference.verificar "$particulas" "$salida" --referencia "$referencia" \
            --csv "$CSV" --etiqueta "${VERSION} ${dist} theta=${theta}" | grep -E "mediano|percentil|máximo"
    done
done

echo "resultados -> $CSV"
