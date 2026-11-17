#!/usr/bin/env bash
# Sequential comparison of the two quadtrees over their settings.
#
#   scripts/sweep_trees.sh <graph> [reps]        (from the root of the repository)
#
# Writes results/timings/trees_seq_<graph>.csv, one line per setting; times
# are the best of `reps` runs (default 5), in ms.
#
#   fixed    : L = 5..11 (grid 2^L x 2^L), m = 0 4 8 16 32 64
#              (m: cells of at most m points are summed directly; 0 = never)
#   adaptive : m = 1 .. 128 (leaf capacity) at D = 16 levels,
#              and D = 10 .. 24 at m = 8 and 16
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
out=results/timings/trees_seq_$graph.csv
echo "graph,n,nnz,tree,L,m,D,cells,P_cond_ms,P_sym_ms,attr_ms,build_ms,centers_ms,walk_ms,err_Frep,err_Z" > "$out"
run() { ./build/tsne_seq "data/$graph" -t "$reps" "$@" | grep '^csv,' | cut -d, -f2- | sed 's|^data/||' >> "$out"; }

for L in 5 6 7 8 9 10 11; do
  for m in 0 4 8 16 32 64; do run -tree fixed -L $L -m $m; done
done
for m in 1 2 4 8 16 32 64 128; do run -tree adaptive -m $m -D 16; done
for D in 10 12 14 20 24; do
  for m in 8 16; do run -tree adaptive -m $m -D $D; done
done
echo "wrote $out ($(($(wc -l < "$out") - 1)) settings)"
