#!/bin/bash
# Verificación de la versión MPI contra la secuencial y la suma directa:
#   1. theta = 0 coincide con la suma directa (N = 5000)
#   2. error con theta = 0.5 contra la suma directa (mediana, p99, máximo)
#   3. con 1, 2, 4 y 8 procesos: aceleraciones iniciales y estado final tras
#      PASOS pasos frente a la secuencial. Con 1 proceso debe ser idéntico bit
#      a bit. Con más, el LET suma algunas masas en otro orden: las
#      aceleraciones difieren en el redondeo (< 1e-10 relativo). Si en algún
#      paso una celda queda justo en el límite lado/d = theta, ese redondeo
#      puede decidir si se abre o no, y la partícula se mueve un poco distinto;
#      por eso el estado final se compara con una tolerancia de 1e-5, mucho
#      menor que el error de la aproximación con theta = 0.5.
#   4. energía conservada en 100 pasos (Plummer, 2000 partículas)
#
# Uso (dentro de WSL, desde la raíz, con secuencial/ y mpi/ compilados):
#   bash benchmarks/verificar_mpi.sh
set -e

N=${N:-20000}
PASOS=${PASOS:-10}
TMP=/tmp/verificar_mpi
MPIRUN="mpirun --oversubscribe"
mkdir -p "$TMP"
fallas=0

echo "== 1 y 2. Contra la suma directa (N = 5000)"
for dist in uniforme plummer concentrado; do
    datos=$TMP/${dist}_5000.txt
    python3 -m data.generador --dist "$dist" --n 5000 --salida "$datos" > /dev/null
    for theta in 0 0.5; do
        $MPIRUN -np 4 ./mpi/bh_mpi "$datos" --theta "$theta" --salida "$TMP/acc.txt" > /dev/null
        echo -n "$dist theta=$theta P=4: "
        if [ "$theta" = "0" ]; then
            python3 -m reference.verificar "$datos" "$TMP/acc.txt" --tol-p99 1e-12 | tail -1 || fallas=$((fallas + 1))
        else
            python3 -m reference.verificar "$datos" "$TMP/acc.txt" | grep -E "mediano|percentil|máximo" | sed "s/ *(partícula.*//" | tr -s ' ' | paste -sd' ' 
        fi
    done
done

echo "== 3. Frente a la secuencial con 1, 2, 4 y 8 procesos (N = $N, $PASOS pasos)"
for dist in uniforme plummer concentrado; do
    datos=$TMP/${dist}_${N}.txt
    python3 -m data.generador --dist "$dist" --n "$N" --salida "$datos" > /dev/null
    ./secuencial/bh_secuencial "$datos" --pasos "$PASOS" --salida "$TMP/acc_sec.txt" --final "$TMP/final_sec.txt" > /dev/null
    for p in 1 2 4 8; do
        $MPIRUN -np "$p" ./mpi/bh_mpi "$datos" --pasos "$PASOS" --salida "$TMP/acc_mpi.txt" --final "$TMP/final_mpi.txt" > /dev/null
        if cmp -s "$TMP/acc_sec.txt" "$TMP/acc_mpi.txt" && cmp -s "$TMP/final_sec.txt" "$TMP/final_mpi.txt"; then
            echo "$dist  P=$p  idéntico bit a bit a la secuencial"
        else
            # Diferencia relativa máxima (aceleraciones) y absoluta máxima (estado final)
            python3 - "$TMP" "$p" "$dist" <<'EOF' || fallas=$((fallas + 1))
import sys
import numpy as np
tmp, p, dist = sys.argv[1], int(sys.argv[2]), sys.argv[3]
a, b = np.loadtxt(f"{tmp}/acc_sec.txt"), np.loadtxt(f"{tmp}/acc_mpi.txt")
fa, fb = np.loadtxt(f"{tmp}/final_sec.txt"), np.loadtxt(f"{tmp}/final_mpi.txt")
rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1)
dfin = np.abs(fa - fb).max()
print(f"{dist}  P={p}  difiere por redondeo: aceleraciones máx {rel.max():.1e} (relativa), estado final máx {dfin:.1e}")
# Con 1 proceso tiene que ser idéntico; con más, solo diferencias de redondeo
sys.exit(1 if p == 1 or rel.max() > 1e-10 or dfin > 1e-5 else 0)
EOF
        fi
    done
done

echo "== 4. Energía (Plummer, N = 2000, 100 pasos, P = 4)"
datos=$TMP/plummer_2000.txt
python3 -m data.generador --dist plummer --n 2000 --salida "$datos" > /dev/null
echo "secuencial:"
./secuencial/bh_secuencial "$datos" --pasos 100 --energia 50 | grep "^energia"
echo "MPI con 4 procesos:"
$MPIRUN -np 4 ./mpi/bh_mpi "$datos" --pasos 100 --energia 50 | grep "^energia"

if [ "$fallas" -eq 0 ]; then
    echo "OK: la versión MPI pasa la verificación"
else
    echo "$fallas verificaciones fallaron"
    exit 1
fi
