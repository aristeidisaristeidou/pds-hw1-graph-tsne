#!/usr/bin/env bash
# sweep_ablation.sh -- ο μικρός πίνακας «τι δίνει η καθεμία» (CLAUDE.md, «Δεν έγιναν», 4): στα
# Pthreads, βασικός / + συγχώνευση / + επικάλυψη / και τα δύο, στα p = 8, 15, 16.
#
#   scripts/sweep_ablation.sh [γύροι]     (από τη ρίζα του repository· ~7 λεπτά με 8 γύρους)
#
# Οι τέσσερις παραλλαγές μετριούνται μαζί, εναλλάξ (περιστροφή ανά γύρο), στην ίδια συνεδρία: το
# μηχάνημα αλλάζει ~10% από μέρα σε μέρα, και η σύγκριση έχει νόημα μόνο έτσι. (Το OpenMP και το Cilk
# έχουν μόνο τη συγχώνευση: βασικός / opt στο scripts/sweep_threads.sh.) Η συγχώνευση ακολουθεί τον
# κανόνα fuse_pays (kernels.h): με -overlap ο κλάδος A έχει kA = round(p/4) threads, άρα στα 8 (kA = 2)
# η συγχώνευση δεν γίνεται. Κάθε μέτρηση μία διεργασία, -t 5 -noref· scripts/envcheck.sh πριν από
# κάθε γράφημα κάθε γύρου. Γράφει results/timings/ablation_<ημ/νία>.csv (+ .log).
set -eu
rounds=${1:-8}
make -s pthreads
day=${DAY:-$(date +%Y-%m-%d)}
out=results/timings/ablation_$day.csv
log=results/timings/ablation_$day.log
echo "round,version,mode,graph,p,beta,sym,attr,build,centers,walk,grad,total,env_ok,time" > "$out"
: > "$log"
runs=()
for mode in base fuse overlap opt; do for p in 8 15 16; do runs+=("$mode $p"); done; done
nv=${#runs[@]}
for r in $(seq 1 "$rounds"); do
  for g in k49_norm_10NN com-Amazon coPapersDBLP; do
    env_ok=0
    for w in $(seq 1 120); do
      if scripts/envcheck.sh >> "$log"; then env_ok=1; break; fi
      sleep 30
    done
    for k in $(seq 0 $((nv - 1))); do
      read -r mode p <<< "${runs[$(( (k + r) % nv ))]}"
      case $mode in
        base) flags="" ;; fuse) flags="-fuse" ;; overlap) flags="-overlap" ;; opt) flags="-fuse -overlap" ;;
      esac
      csv=$(TSNE_THREADS=$p ./build/tsne_pthreads "data/$g" -noref -t 5 $flags | grep '^csv,' || true)
      echo "$r,pthreads,$mode,$g,$p,$(echo "$csv" | cut -d, -f10-16),$(echo "$csv" | awk -F, '{print $NF}'),$env_ok,$(date +%s)" >> "$out"
    done
    echo "round $r: $g done (env_ok=$env_ok, $(date +%H:%M:%S))" | tee -a "$log"
  done
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
