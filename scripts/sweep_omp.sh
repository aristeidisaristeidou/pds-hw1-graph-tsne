#!/usr/bin/env bash
# OpenMP: how the rows and the points are shared among the threads, for
# p = 1 2 4 8 16 threads (adaptive tree, m = 16, D = 16).
#
#   scripts/sweep_omp.sh <graph> [reps]          (from the root of the repository)
#
# Writes results/timings/omp_split_<graph>.csv, one line per (p, split).
# Times are medians over `reps` whole runs after a warm-up (default 7), in ms.
#
#   split = static | dynamic,16 | dynamic,64 | dynamic,256 | guided
#             OMP_SCHEDULE for every row loop and for the walk (schedule(runtime))
#           nnz
#             TSNE_SPLIT=nnz: every thread one block of rows with equal nonzeros
#             (the walk, which has no rows, then uses dynamic,64)
#   sym   = search | cursors   (TSNE_SYM; matters only with weights: k49_norm_10NN)
set -eu
graph=${1:?usage: scripts/sweep_omp.sh <graph> [reps]}
reps=${2:-7}

make -s openmp
out=results/timings/omp_split_$graph.csv
echo "p,split,sym,graph,n,nnz,tree,L,m,D,quads,P_cond_ms,P_sym_ms,attr_ms,build_ms,centers_ms,walk_ms,grad_ms,err_Frep,err_Z" > "$out"
run() {   # run <p> <split> <sym>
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
