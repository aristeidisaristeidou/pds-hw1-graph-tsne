#!/usr/bin/env bash
# Παρεμβολή στο υλικό: κλάδος A (pA threads) και κλάδος R (pR threads) σε δύο διεργασίες,
# μόνες τους και ταυτόχρονα. Τρέχει από το graph-t-sne/.
g=${1:-coPapersDBLP}; pA=${2:-4}; pR=${3:-12}
B=../prototypes/overlap_omp
q() { grep serial | sed 's/  */ /g'; }
echo "== $g: alone"
SKIP=R OMP_NUM_THREADS=$pA $B data/$g 15 | q | sed "s/^/A alone p=$pA:/"
SKIP=A OMP_NUM_THREADS=$pR $B data/$g 15 | q | sed "s/^/R alone p=$pR:/"
for what in R A; do
  at=$(( $(date +%s) + 25 ))   # χρόνος για να διαβάσουν και οι δύο τα δεδομένα
  if [ $what = R ]; then nA=80; nR=25; else nA=25; nR=60; fi
  SKIP=R START_AT=$at OMP_NUM_THREADS=$pA $B data/$g $nA > ${TMPDIR:-/tmp}/oA.txt &
  SKIP=A START_AT=$at OMP_NUM_THREADS=$pR $B data/$g $nR > ${TMPDIR:-/tmp}/oR.txt &
  wait
  if [ $what = R ]; then q < ${TMPDIR:-/tmp}/oR.txt | sed "s/^/R while A runs:/"
  else q < ${TMPDIR:-/tmp}/oA.txt | sed "s/^/A while R runs:/"; fi
done
