#!/usr/bin/env bash
# sweep_direct_tile.sh -- το tiling του ακριβούς O(n^2) (bh.h, direct_pairs_block), σε κάθε έκδοση
# και κάθε p (27/11).
#
#   scripts/sweep_direct_tile.sh [γύροι]        (από τη ρίζα του repository· ~3 λεπτά ανά γύρο)
#
# Με τα build/crossover_<έκδοση> (scripts/crossover.c: διάμεσος για ~0,2 s, τουλάχιστον 3 φορές, μετά
# από προθέρμανση), τα πρώτα n σημεία του Y0 του k49_norm_10NN, n = 8.000 / 16.000 / 38.547 (γύρω από
# το όριο 32n = L2). Παραλλαγές του κομματιού C (TSNE_DIRECT_TILE): 0 = χωρίς tiling (ολόκληρες
# γραμμές, ο τρόπος πριν από το tiling), rule = ο κανόνας του κώδικα (L1 / 128 = 256 εδώ), 128, 512.
# Σε κάθε γύρο όλοι οι συνδυασμοί με άλλη σειρά (περιστροφή)· πριν από κάθε γύρο ο έλεγχος του
# περιβάλλοντος (scripts/envcheck.sh, στο log· αν αποτύχει, αναμονή ως 10 λεπτά). Γράφει
# results/timings/direct_tile_<ημ/νία>.csv: round, version, p, tile, n, bh_ms, direct_ms. Το OpenMP με
# GOMP_SPINCOUNT=3000000, όπως παντού. Σύνοψη: scripts/summarize_direct_tile.py.
# Για έλεγχο ενός κομματιού με περισσότερους γύρους: NS="16000" TILES="0 rule" VERSIONS="openmp"
# PS="4 6" SEQ=0 DAY=2026-11-27_check scripts/sweep_direct_tile.sh 12
set -eu
rounds=${1:-3}
make -s crossover
out=results/timings/direct_tile_${DAY:-$(date +%Y-%m-%d)}.csv
log=${out%.csv}.log
ns=${NS:-8000 16000 38547}
echo "round,version,p,tile,n,bh_ms,direct_ms" > "$out"
: > "$log"
runs=()
for t in ${TILES:-0 rule 128 512}; do
  [ "${SEQ:-1}" = 1 ] && runs+=("seq 1 $t")
  for v in ${VERSIONS:-openmp cilk pthreads}; do
    for p in ${PS:-1 2 4 6 8 12 14 15 16}; do runs+=("$v $p $t"); done
  done
done
nr=${#runs[@]}
# το βήμα της περιστροφής: ο μικρότερος από 5, 7, 11, 13 που είναι πρώτος με το nr
step=1
for s in 5 7 11 13; do
  a=$s; b=$nr; while [ "$b" -gt 0 ]; do c=$((a % b)); a=$b; b=$c; done
  [ "$a" = 1 ] && { step=$s; break; }
done
for r in $(seq 1 "$rounds"); do
  for w in $(seq 1 20); do scripts/envcheck.sh >> "$log" && break; sleep 30; done
  for k in $(seq 0 $((nr - 1))); do
    # βήμα πρώτο με το nr (περνά όλους μία φορά), ώστε οι γειτονικοί συνδυασμοί (ίδια έκδοση,
    # διπλανά p) να μην τρέχουν πάντα ο ένας μετά τον άλλο· και αρχή που αλλάζει ανά γύρο
    read -r v p t <<< "${runs[$(( (k * step + r * 13) % nr ))]}"
    tile=(); [ "$t" != rule ] && tile=(TSNE_DIRECT_TILE="$t")
    env "${tile[@]}" GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$p CILK_NWORKERS=$p TSNE_THREADS=$p \
      ./build/crossover_$v data/k49_norm_10NN $ns | grep '^crossover,[0-9]' |
      sed "s/^crossover,\([0-9]*\),\([^,]*\),\([^,]*\),.*/$r,$v,$p,$t,\1,\2,\3/" >> "$out"
  done
  echo "round $r/$rounds done $(date +%H:%M:%S)" | tee -a "$log"
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
