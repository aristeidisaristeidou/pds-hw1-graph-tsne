#!/usr/bin/env bash
# sweep_crossover.sh -- «κάτω από ποιο n κερδίζει το ακριβές» (scripts/crossover.c), για κάθε έκδοση.
#
#   scripts/sweep_crossover.sh [γύροι]          (από τη ρίζα του repository· ~3 λεπτά ανά γύρο)
#
# 4 εκδόσεις (seq, OpenMP, Cilk, Pthreads), p = 1 και 15, τα πρώτα n σημεία του Y0 του
# k49_norm_10NN. Σε κάθε γύρο οι εκδόσεις με άλλη σειρά (περιστροφή)· πριν από κάθε γύρο ο
# έλεγχος του περιβάλλοντος (scripts/envcheck.sh, γράφεται στο log· αν αποτύχει, αναμονή ως 10
# λεπτά). Γράφει results/timings/crossover_<ημ/νία>.csv: round, version, p, n, BH ms (κατασκευή +
# κέντρα + walk), ακριβές ms, ακριβές / BH. Το OpenMP με GOMP_SPINCOUNT=3000000, όπως παντού.
# DAY=<όνομα> αλλάζει το όνομα του αρχείου (crossover_<DAY>.csv)· ένα υπάρχον αρχείο δεν σβήνεται
# (FORCE=1 για να ξαναγραφτεί). Το TSNE_DIRECT_TILE περνά στο ακριβές (0 = χωρίς tiling, bh.h).
set -eu
rounds=${1:-3}
make -s crossover
out=results/timings/crossover_${DAY:-$(date +%Y-%m-%d)}.csv
if [ -e "$out" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$out exists (DAY=<other name>, or FORCE=1 to overwrite)" >&2; exit 1
fi
log=${out%.csv}.log
ns="100 150 200 250 350 500 700 1000 1250 1500 1750 2000 2500 3000 4000 6000 8000 12000 16000 24000 38547"
echo "round,version,p,n,bh_ms,direct_ms,direct_over_bh" > "$out"
: > "$log"
runs=("seq 1" "openmp 1" "openmp 15" "cilk 1" "cilk 15" "pthreads 1" "pthreads 15")
nr=${#runs[@]}
for r in $(seq 1 "$rounds"); do
  for w in $(seq 1 20); do scripts/envcheck.sh >> "$log" && break; sleep 30; done
  for k in $(seq 0 $((nr - 1))); do
    read -r v p <<< "${runs[$(( (k + r) % nr ))]}"
    GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$p CILK_NWORKERS=$p TSNE_THREADS=$p \
      ./build/crossover_$v data/k49_norm_10NN $ns | grep '^crossover,[0-9]' |
      sed "s/^crossover,/$r,$v,$p,/" >> "$out"
  done
  echo "round $r/$rounds done" | tee -a "$log"
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
