#!/usr/bin/env bash
# Σειριακή σύγκριση των δύο quadtrees (walk με quads) σε όλες τις ρυθμίσεις τους.
#
#   scripts/sweep_trees.sh <graph> [reps]        (από τη ρίζα του repository)
#
# Γράφει results/timings/trees_quads_seq_<graph>.csv, μία γραμμή ανά ρύθμιση.
# Χρόνοι: διάμεσοι από `reps` ολόκληρες εκτελέσεις μετά από προθέρμανση
# (προεπιλογή 5), σε ms.
#
#   fixed    : L = 6..10 (πλέγμα 2^L x 2^L), m = 8 16 32 64
#              (m: κελιά με το πολύ m σημεία αθροίζονται απευθείας)
#   adaptive : m = 8 16 32 64 (χωρητικότητα φύλλου), D = 16 επίπεδα
#
# (Το results/timings/trees_seq_<graph>.csv βγήκε από παλιότερη έκδοση αυτού του
# script, commit 93542cb: ένα walk ανά δέντρο, κάθε φάση επαναλαμβανόμενη στη σειρά.)
set -eu
graph=${1:?usage: scripts/sweep_trees.sh <graph> [reps] [--prediction-written]}
reps=${2:-5}

# Το coPapersDBLP δεν έπρεπε να χρονομετρηθεί πριν προβλεφθούν οι χρόνοι του από τα
# άλλα δύο (η εκφώνηση ζητά: πρόβλεψη, μετά μέτρηση). Η πρόβλεψη γράφτηκε (4f3e611).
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
