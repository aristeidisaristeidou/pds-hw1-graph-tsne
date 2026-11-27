#!/usr/bin/env bash
# sweep_synth.sh -- χρόνοι στα συνθετικά γραφήματα του 1 εκατ. κόμβων (scripts/make_synthetic.py),
# το «άγνωστο γράφημα» της εκφώνησης. Χωρίς τιμές αναφοράς (-noref).
#
#   scripts/sweep_synth.sh [γύροι]      (από τη ρίζα του repository, αφού make όλες τις εκδόσεις)
#
# seq gcc / seq clang (1 thread), κανονικά και -fuse· OpenMP, Cilk, Pthreads στα 8, 15, 16, κανονικά
# και -fuse· Pthreads και -fuse -overlap. OpenMP με GOMP_SPINCOUNT=3000000 (απόφαση 27/11).
# -t 3. Γράφει results/timings/synth_<ημ/νία>.csv (φάσεις και ο συνολικός χρόνος, wall, ms).
set -eu
rounds=${1:-3}
out=results/timings/synth_$(date +%Y-%m-%d).csv
echo "round,graph,version,p,mode,beta,sym,attr,build,centers,walk,grad,total" > "$out"
run() {   # run <γράφημα> <έκδοση> <p> <σημαίες>
  local g=$1 v=$2 p=$3 f=$4 csv
  csv=$(GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$p CILK_NWORKERS=$p TSNE_THREADS=$p \
        ./build/tsne_$v "data/$g" -noref -t 3 $f | grep '^csv,')
  echo "$r,$g,$v,$p,\"${f:-normal}\",$(echo "$csv" | cut -d, -f10-16),$(echo "$csv" | awk -F, '{print $NF}')" >> "$out"
}
for r in $(seq 1 "$rounds"); do
  for g in synth1M_w synth1M_u; do
    for v in seq seq_clang; do run $g $v 1 ""; run $g $v 1 "-fuse"; done
    for p in 8 15 16; do
      for v in openmp cilk pthreads; do run $g $v $p ""; run $g $v $p "-fuse"; done
      run $g pthreads $p "-fuse -overlap"
    done
    echo "round $r/$rounds: $g done"
  done
done
echo "wrote $out"
