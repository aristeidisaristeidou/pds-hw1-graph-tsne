#!/usr/bin/env bash
# Sequential comparison of the two quadtrees (walk with quads) over their settings.
#
#   scripts/sweep_trees.sh <graph> [reps]        (from the root of the repository)
#
# Writes results/timings/trees_quads_seq_<graph>.csv, one line per setting.
# Times are medians over `reps` whole runs after a warm-up (default 5), in ms.
#
#   fixed    : L = 6..10 (grid 2^L x 2^L), m = 8 16 32 64
#              (m: cells of at most m points are summed directly)
#   adaptive : m = 8 16 32 64 (leaf capacity), D = 16 levels
#
# (results/timings/trees_seq_<graph>.csv came from the earlier version of this
# script, commit 93542cb: one walk per tree, each phase repeated in a row.)
set -eu
graph=${1:?usage: scripts/sweep_trees.sh <graph> [reps] [--prediction-written]}
reps=${2:-5}

# coPapersDBLP must not be timed before its times have been predicted from
# the other two graphs (the statement asks: predict, then measure).
if [ "$graph" = coPapersDBLP ] && [ "${3:-}" != --prediction-written ]; then
  echo "coPapersDBLP: write the prediction in NOTES.md first, then add --prediction-written" >&2
  exit 1
fi

make -s seq
out=results/timings/trees_quads_seq_$graph.csv
echo "graph,n,nnz,tree,L,m,D,quads,P_cond_ms,P_sym_ms,attr_ms,build_ms,centers_ms,walk_ms,grad_ms,err_Frep,err_Z" > "$out"
run() { ./build/tsne_seq "data/$graph" -t "$reps" "$@" | grep '^csv,' | cut -d, -f2- | sed 's|^data/||' >> "$out"; }

for L in 6 7 8 9 10; do
  for m in 8 16 32 64; do run -tree fixed -L $L -m $m; done
done
for m in 8 16 32 64; do run -tree adaptive -m $m -D 16; done
echo "wrote $out ($(($(wc -l < "$out") - 1)) settings)"
