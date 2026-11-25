#!/usr/bin/env bash
# OpenMP: πώς μοιράζονται οι γραμμές και τα σημεία στα threads, για
# p = 1 2 4 8 16 (adaptive δέντρο, m = 16, D = 16).
#
#   scripts/sweep_omp.sh <graph> [reps]          (από τη ρίζα του repository)
#
# Γράφει results/timings/omp_split_<graph>.csv, μία γραμμή ανά (p, split). Χρόνοι:
# διάμεσοι από `reps` ολόκληρες εκτελέσεις μετά από προθέρμανση (προεπιλογή 7), ms.
#
#   split = static | dynamic,16 | dynamic,64 | dynamic,256 | guided
#             OMP_SCHEDULE για κάθε βρόχο γραμμών και για το walk
#           nnz
#             TSNE_SPLIT=nnz: κάθε thread ένα μπλοκ γραμμών με ίσα μη μηδενικά
#             (το walk, που δεν έχει γραμμές, χρησιμοποιεί τότε dynamic,64)
#   sym   = search | cursors   (TSNE_SYM· έχει σημασία μόνο με βάρη: k49_norm_10NN)
set -eu
graph=${1:?usage: scripts/sweep_omp.sh <graph> [reps]}
reps=${2:-7}

make -s openmp
out=results/timings/omp_split_$graph.csv
echo "p,split,sym,graph,n,nnz,tree,L,m,D,quads,P_cond_ms,P_sym_ms,attr_ms,build_ms,centers_ms,walk_ms,grad_ms,err_Frep,err_Z" > "$out"
# run <p> <split> <sym>: μία εκτέλεση. Από την έξοδο κρατά τη γραμμή csv,... και
# βάζει μπροστά της τα p, split, sym (το split σε εισαγωγικά, γιατί έχει κόμμα).
run() {
  local p=$1 split=$2 sym=$3 sched=$2 nnz=
  if [ "$split" = nnz ]; then sched=dynamic,64; nnz=nnz; fi
  OMP_NUM_THREADS=$p OMP_SCHEDULE=$sched TSNE_SPLIT=$nnz TSNE_SYM=$sym \
    ./build/tsne_openmp "data/$graph" -tree adaptive -m 16 -D 16 -t "$reps" |
    grep '^csv,' | cut -d, -f2- | sed "s|^data/||; s|^|$p,\"$split\",$sym,|" >> "$out"
}

syms=search
[ "$graph" = k49_norm_10NN ] && syms="search cursors"
for p in 1 2 4 8 16; do
  for split in static dynamic,16 dynamic,64 dynamic,256 guided nnz; do
    for sym in $syms; do run $p $split $sym; done
  done
done
echo "wrote $out ($(($(wc -l < "$out") - 1)) settings)"
