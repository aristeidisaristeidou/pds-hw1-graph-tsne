#!/usr/bin/env bash
# final_runs.sh -- οι τελικές μετρήσεις του report με τον κανόνα των δύο σταδίων (απόφαση του
# χρήστη, 28/11 ~03:00· scripts/ci.py):
#   1ο στάδιο: κάθε σημείο 10 εκτελέσεις (10 διεργασίες, σε 10 γύρους, με εναλλαγή της σειράς)·
#   2ο στάδιο: από αυτές τις 10 υπολογίζεται ΜΙΑ φορά πόσες χρειάζεται κάθε σημείο ώστε το 95%
#   διάστημα του διαμέσου να είναι το πολύ ±5%, ως 30 (scripts/need_runs.py)· όλα τα σημεία του ίδιου
#   (γραφήματος, p) παίρνουν τον ίδιο αριθμό, για να μένουν ζευγαρωτές οι συγκρίσεις στο ίδιο p· οι
#   επιπλέον τρέχουν όλες, χωρίς να ξανακοιτάξουμε. Όσα μένουν > ±5% και με 30: ασταθή.
# Με τη σειρά: η κύρια σάρωση (sweep_threads.sh, όλες οι εκδόσεις, base / opt, p = 1-32, τα 3
# δοσμένα και τα 3 συνθετικά), οι δύο πίνακες «τι δίνει η καθεμία» (sweep_ablation.sh), το
# crossover (sweep_crossover.sh), ο πίνακας συμφωνίας, οι συνόψεις και τα γραφήματα.
#
#   scripts/final_runs.sh            (από τη ρίζα του repository· ~5 ώρες· D=<όνομα> για άλλο όνομα)
#
# Όλα σε μία συνεδρία· αναμονή 1 s μετά από κάθε εκτέλεση με p > λογικά CPU (sweep_threads.sh)·
# scripts/envcheck.sh πριν από κάθε γράφημα κάθε γύρου. Η πρόοδος στο results/timings/final_<D>.log.
set -eu
D=${D:-2026-11-28ci}
T=results/timings
log=$T/final_$D.log
SYNTH="synth1M_w synth1M_u synthR_coPapersDBLP"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$log"; }

say "start (D=$D)"
# ---- 1. Η κύρια σάρωση
SYNTH="$SYNTH" ROUNDS=10 FULL_ROUNDS=10 SYNTH_ROUNDS=10 DAY=$D scripts/sweep_threads.sh > /dev/null
python3 scripts/need_runs.py $T/threads_$D.csv graph,version,mode,p total --unit graph,p \
  > $T/threads_${D}_need.txt 2>> "$log"
say "threads: stage 1 done"
SYNTH="$SYNTH" START=11 ROUNDS=30 FULL_ROUNDS=30 SYNTH_ROUNDS=30 NEED=$T/threads_${D}_need.txt DAY=$D \
  scripts/sweep_threads.sh > /dev/null
say "threads: stage 2 done"

# ---- 2. «Τι δίνει η καθεμία» (Pthreads, Cilk: base / fuse / overlap / opt στα 8, 15, 16)
for v in pthreads cilk; do
  VERSION=$v DAY=${D}_$v scripts/sweep_ablation.sh 10 > /dev/null
  python3 scripts/need_runs.py $T/ablation_${D}_$v.csv graph,mode,p total --unit graph,p \
    > $T/ablation_${D}_${v}_need.txt 2>> "$log"
  START=11 NEED=$T/ablation_${D}_${v}_need.txt VERSION=$v DAY=${D}_$v scripts/sweep_ablation.sh 30 > /dev/null
  say "ablation $v done"
done

# ---- 3. Crossover (μία διεργασία μετρά όλα τα n μιας έκδοσης και ενός p: μονάδα «έκδοση p»)
DAY=$D scripts/sweep_crossover.sh 10 > /dev/null
python3 scripts/need_runs.py $T/crossover_$D.csv version,p,n direct_over_bh --unit version,p --per-unit \
  > $T/crossover_${D}_need.txt 2>> "$log"
START=11 NEED=$T/crossover_${D}_need.txt DAY=$D scripts/sweep_crossover.sh 30 > /dev/null
say "crossover done"

# ---- 4. Πίνακας συμφωνίας (δεν είναι μέτρηση χρόνου· ο driver άλλαξε μόνο στο τύπωμα, 28/11)
scripts/make_outputs.sh > /dev/null
python3 scripts/agreement.py --csv results/outputs/agreement_$D.csv > results/outputs/agreement_$D.txt
say "agreement done"

# ---- 5. Συνόψεις και γραφήματα
python3 scripts/summarize_threads.py $T/threads_$D.csv --csv $T/threads_${D}_summary.csv > $T/threads_${D}_summary.txt
for v in pthreads cilk; do
  python3 scripts/summarize_threads.py $T/ablation_${D}_$v.csv --csv $T/ablation_${D}_${v}_summary.csv \
    > $T/ablation_${D}_${v}_summary.txt
done
python3 scripts/summarize_crossover.py $T/crossover_$D.csv > $T/crossover_$D.txt
for lang in en el; do
  PLOT_LANG=$lang python3 scripts/plot_threads.py $T/threads_${D}_summary.csv figures > /dev/null
  PLOT_LANG=$lang python3 scripts/plot_crossover.py $T/crossover_$D.csv figures > /dev/null
done
python3 scripts/plot_renumber.py $T/threads_${D}_summary.csv figures > $T/threads_${D}_renumber.txt
say "all done"
