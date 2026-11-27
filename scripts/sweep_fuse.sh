#!/usr/bin/env bash
# sweep_fuse.sh -- μελέτη για τον κανόνα της συγχώνευσης (απόφαση Α, 27/11): πότε κερδίζει το ένα
# πέρασμα (συμμετρικοποίηση + έλξη μαζί) σε κάθε p, όχι μόνο στα πολλά threads.
#
#   python3 scripts/make_synthetic.py --fusetest-only      (μία φορά: data/synthF_*)
#   scripts/sweep_fuse.sh [γύροι]                          (~20 λεπτά με 3 γύρους)
#   GRAPHS="synthF_200k_d6_w ..." DAY=2026-11-27_part2 scripts/sweep_fuse.sh   (μόνο αυτά, άλλο αρχείο)
#   VARIANTS="never always rec24 rec32" PS="1 2 4 8 15" ...                    (τρόποι, p)
#
# Γραφήματα: τα synthF_* (τυχαία, n = 200.000 με μέσο βαθμό 4-64, και 50.000 με 16, με και χωρίς
# βάρη) και τα τρία δοσμένα. OpenMP (gcc) και Cilk (clang): ο πυρήνας είναι κοινός (kernels.h), αλλά
# κάθε compiler τον μεταγλωττίζει αλλιώς. p = 1 2 3 4 6 8 15. Παραλλαγές: -fuse με TSNE_FUSE=always
# (ένα πέρασμα) και TSNE_FUSE=never (δύο περάσματα)· και στις δύο η γραμμή «P: symmetrize» του
# driver περιέχει και την έλξη, άρα συγκρίνεται αυτή (στήλη sym). Μία διεργασία ανά μέτρηση
# (-t 5 -noref), γύροι με περιστροφή, scripts/envcheck.sh πριν από κάθε γράφημα.
# Γράφει results/timings/fuse_study_<ημ/νία>.csv (+ .log).
set -eu
rounds=${1:-3}
VARIANTS=${VARIANTS:-"always never"}   # και rec24 rec32: οι εγγραφές του (3), kernels.h
PS=${PS:-"1 2 3 4 6 8 15"}
make -s openmp cilk
day=${DAY:-$(date +%Y-%m-%d)}
out=results/timings/fuse_study_$day.csv
log=results/timings/fuse_study_$day.log
echo "round,version,variant,graph,p,beta,sym,attr,build,centers,walk,grad,total,env_ok,time" > "$out"
: > "$log"
graphs=${GRAPHS:-"$(ls data/synthF_*-Y0.mat 2>/dev/null | sed 's|data/||; s|-Y0.mat||' | sort -V) k49_norm_10NN com-Amazon coPapersDBLP"}
for r in $(seq 1 "$rounds"); do
  for g in $graphs; do
    nr=""; case $g in synth*) nr=-noref ;; esac
    env_ok=0
    for w in $(seq 1 120); do
      if scripts/envcheck.sh >> "$log"; then env_ok=1; break; fi
      sleep 30
    done
    runs=()
    for v in openmp cilk; do for f in $VARIANTS; do for p in $PS; do runs+=("$v $f $p"); done; done; done
    nv=${#runs[@]}
    for k in $(seq 0 $((nv - 1))); do
      read -r v f p <<< "${runs[$(( (k + r * nv / rounds) % nv ))]}"
      csv=$(TSNE_FUSE=$f GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$p CILK_NWORKERS=$p \
            "./build/tsne_$v" "data/$g" $nr -fuse -t 5 | grep '^csv,' || true)
      echo "$r,$v,$f,$g,$p,$(echo "$csv" | cut -d, -f10-16),$(echo "$csv" | awk -F, '{print $NF}'),$env_ok,$(date +%s)" >> "$out"
    done
    echo "round $r: $g done (env_ok=$env_ok, $(date +%H:%M:%S))" | tee -a "$log"
  done
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
