#!/usr/bin/env bash
# Το μέγεθος του κομματιού (grain) στο OpenMP και στο OpenCilk, για 8 και 16 threads.
#
#   scripts/sweep_grain.sh <graph> [reps] [rounds]     (από τη ρίζα του repository)
#
# Γράφει results/timings/grain_<graph>.csv. Κάθε ρύθμιση τρέχει `rounds` φορές (προεπιλογή
# 3), εναλλάξ με τις άλλες, ώστε μια κακή στιγμή του μηχανήματος να μη χτυπήσει μόνο μία·
# κάθε φορά δίνει τους διάμεσους από `reps` ολόκληρες εκτελέσεις (προεπιλογή 5).
#
#   OpenMP:  OMP_SCHEDULE=dynamic,<g>  για όλους τους βρόχους γραμμών και το walk
#   OpenCilk: TSNE_GRAIN=<g>            το ίδιο· και TSNE_GRAIN=auto (min(2048, n / 8p))
#
# Ο στόχος δεν είναι το «καλύτερο g για αυτό το γράφημα», αλλά τα όρια του πλατό: από
# πόσο μικρό g κυριαρχεί το κόστος του συντονισμού (μηχάνημα) και από πόσο μεγάλο μένουν
# threads χωρίς δουλειά (n / p).
set -eu
graph=${1:?usage: scripts/sweep_grain.sh <graph> [reps] [rounds]}
reps=${2:-5}
rounds=${3:-3}

make -s openmp cilk
out=results/timings/grain_$graph.csv
echo "version,p,grain,round,graph,n,nnz,tree,L,m,D,quads,P_cond_ms,P_sym_ms,attr_ms,build_ms,centers_ms,walk_ms,grad_ms,err_Frep,err_Z" > "$out"
# run <version> <p> <grain> <round>: μία εκτέλεση· κρατά τη γραμμή csv,... με τα στοιχεία μπροστά.
run() {
  local v=$1 p=$2 g=$3 r=$4
  if [ "$v" = openmp ]; then
    OMP_NUM_THREADS=$p OMP_SCHEDULE=dynamic,$g ./build/tsne_openmp "data/$graph" -t "$reps"
  else
    CILK_NWORKERS=$p TSNE_GRAIN=$g ./build/tsne_cilk "data/$graph" -t "$reps"
  fi | grep '^csv,' | cut -d, -f2- | sed "s|^data/||; s|^|$v,$p,$g,$r,|" >> "$out"
}
for r in $(seq 1 "$rounds"); do
  for p in 8 16; do
    for g in 1 4 16 64 256 1024 4096; do run openmp $p $g $r; run cilk $p $g $r; done
    run cilk $p auto $r
  done
done
echo "wrote $out ($(($(wc -l < "$out") - 1)) runs)"
