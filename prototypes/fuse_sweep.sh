#!/usr/bin/env bash
# Σάρωση του fuse.c: 3 γραφήματα x OpenMP/Cilk x p, 7 γύροι (από το graph-t-sne/).
out=../prototypes/fuse_2026-11-26.csv
echo "graph,version,p,fused,beta_ms,sym_ms,attr_ms,tree_walk_grad_ms,total_ms" > $out
for g in k49_norm_10NN com-Amazon coPapersDBLP; do
  for p in 1 2 4 8 12 15 16; do
    OMP_NUM_THREADS=$p ../prototypes/fuse_omp data/$g 7 | grep -E '^csv|DIFFERENT' | sed 's/^csv,data\///' >> $out
    CILK_NWORKERS=$p ../prototypes/fuse_cilk data/$g 7 | grep -E '^csv|DIFFERENT' | sed 's/^csv,data\///' >> $out
  done
done
echo "wrote $out"
