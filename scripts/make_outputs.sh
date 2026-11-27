#!/usr/bin/env bash
# make_outputs.sh -- τα αποτελέσματα (beta, F_attr, F_rep, Z) κάθε έκδοσης για κάθε γράφημα, και ο
# πίνακας συμφωνίας (scripts/agreement.py). Η εκφώνηση ζητά να αποθηκεύονται στο repo.
#
#   scripts/make_outputs.sh            (από τη ρίζα του repository· ~3 λεπτά)
#
# Γράφει results/outputs/<έκδοση>/<γράφημα>.{beta,Fattr,Frep}.bin και .Z.txt (src/common/output.c),
# για: seq, seq_clang, openmp, cilk, pthreads (βασικός τρόπος) και openmp_opt (-fuse), cilk_opt και
# pthreads_opt (-fuse -overlap: οι ίδιες ρυθμίσεις με τον «opt» των μετρήσεων, scripts/sweep_threads.sh). Οι παράλληλες με 15 threads (η προεπιλογή των μετρήσεων: το 16ο
# λογικό CPU μένει για το λειτουργικό). Γραφήματα: τα τρία δοσμένα και τα δύο συνθετικά (με -noref:
# δεν έχουν τιμές αναφοράς· python3 scripts/make_synthetic.py αν λείπουν).
# Μετά: python3 scripts/agreement.py > results/outputs/agreement_<ημ/νία>.txt
# ONLY="cilk_opt pthreads" τρέχει μόνο αυτές τις εκδόσεις (οι άλλες μένουν όπως είναι στο δίσκο).
#
# Τα .bin είναι μεγάλα (~37 MB ανά έκδοση για τα τρία δοσμένα, ~80 MB για τα συνθετικά) και ΔΕΝ
# μπαίνουν στο git (.gitignore) μέχρι να αποφασίσει ο χρήστης ποια θα μπουν (πρόταση: μόνο του seq
# gcc για τα τρία δοσμένα, και ο πίνακας συμφωνίας για όλες).
set -eu
P=${P:-15}
make -s seq seq_clang openmp cilk pthreads
graphs="k49_norm_10NN com-Amazon coPapersDBLP synth1M_w synth1M_u"
runs=("seq|" "seq_clang|" "openmp|" "cilk|" "pthreads|" "openmp_opt|-fuse" "cilk_opt|-fuse -overlap" "pthreads_opt|-fuse -overlap")
for g in $graphs; do
  [ -f "data/$g.mat" ] || { echo "skip $g (data/$g.mat missing)"; continue; }
  nr=""; case $g in synth*) nr=-noref ;; esac
  for run in "${runs[@]}"; do
    name=${run%%|*}; flags=${run#*|}; exe=${name%_opt}
    [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $name "* ]] || continue
    mkdir -p "results/outputs/$name"
    GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$P CILK_NWORKERS=$P TSNE_THREADS=$P \
      "./build/tsne_$exe" "data/$g" $nr $flags -o "results/outputs/$name" > "results/outputs/$name/$g.log"
    echo "$g $name done"
  done
done
