#!/usr/bin/env bash
# sweep_ablation.sh -- ο μικρός πίνακας «τι δίνει η καθεμία» (CLAUDE.md, «Δεν έγιναν», 4): βασικός /
# + συγχώνευση / + επικάλυψη / και τα δύο, στα Pthreads (προεπιλογή) ή στο Cilk, ανά p.
#
#   scripts/sweep_ablation.sh [γύροι]     (από τη ρίζα του repository· ~7 λεπτά με 8 γύρους)
#
# Οι παραλλαγές μετριούνται μαζί, εναλλάξ (περιστροφή ανά γύρο), στην ίδια συνεδρία: το μηχάνημα
# αλλάζει ~10% από μέρα σε μέρα, και η σύγκριση έχει νόημα μόνο έτσι. (Το OpenMP έχει μόνο τη
# συγχώνευση: βασικός / opt στο scripts/sweep_threads.sh.) Η συγχώνευση ακολουθεί τον κανόνα
# fuse_pays (kernels.h)· η επικάλυψη δίνει στον κλάδο A kA = round(p/4) threads (Pthreads) ή σκέλη
# (Cilk, capped_for). Κάθε μέτρηση μία διεργασία, -t 5 -noref· scripts/envcheck.sh πριν από κάθε
# γράφημα κάθε γύρου. Γράφει results/timings/ablation_<DAY>.csv (+ .log)· σύνοψη:
# scripts/summarize_threads.py.
#
# Μεταβλητές (όλες προαιρετικές· χωρίς αυτές, ο αρχικός πίνακας των Pthreads):
#   VERSION=pthreads|cilk           η έκδοση
#   MODES="base fuse overlap opt"   οι τρόποι (opt = -fuse -overlap)
#   PS="8 15 16"                    τα p για τα GRAPHS
#   GRAPHS="k49_norm_10NN com-Amazon coPapersDBLP"
#   SYNTH="synth1M_w synth1M_u"     επιπλέον γραφήματα με τα δικά τους p (SYNTH_PS, "1 4 8 15 16")
#   KAS="1 2 3"                     σάρωση του kA (TSNE_OVERLAP_A): κάθε τρόπος με επικάλυψη μία φορά
#                                   ανά kA < p, με όνομα <τρόπος>_ka<k> (π.χ. opt_ka3)
#   DAY=<όνομα>                     το όνομα του αρχείου
set -eu
rounds=${1:-8}
VERSION=${VERSION:-pthreads}
MODES=${MODES:-base fuse overlap opt}
PS=${PS:-8 15 16}
GRAPHS=${GRAPHS:-k49_norm_10NN com-Amazon coPapersDBLP}
SYNTH=${SYNTH:-}
SYNTH_PS=${SYNTH_PS:-1 4 8 15 16}
KAS=${KAS:-}
case $VERSION in
  pthreads) threads=TSNE_THREADS ;;
  cilk) threads=CILK_NWORKERS ;;
  *) echo "VERSION: pthreads or cilk" >&2; exit 1 ;;
esac
make -s "$VERSION"
day=${DAY:-$(date +%Y-%m-%d)}
out=results/timings/ablation_$day.csv
log=results/timings/ablation_$day.log
if [ -e "$out" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$out exists (DAY=<other name>, or FORCE=1 to overwrite)" >&2; exit 1
fi
echo "round,version,mode,graph,p,beta,sym,attr,build,centers,walk,grad,total,env_ok,time" > "$out"
: > "$log"

# Οι μετρήσεις ενός γραφήματος: "τρόπος p kA" (kA = - : ο κανόνας).
runs_for() {
  local ps=$1 runs=() mode p k
  for mode in $MODES; do
    for p in $ps; do
      if [ -n "$KAS" ] && { [ "$mode" = overlap ] || [ "$mode" = opt ]; }; then
        for k in $KAS; do [ "$k" -lt "$p" ] && runs+=("${mode}_ka$k $p $k"); done
      else
        runs+=("$mode $p -")
      fi
    done
  done
  printf '%s\n' "${runs[@]}"
}

for r in $(seq 1 "$rounds"); do
  for g in $GRAPHS $SYNTH; do
    ps=$PS
    for s in $SYNTH; do [ "$g" = "$s" ] && ps=$SYNTH_PS; done
    mapfile -t runs < <(runs_for "$ps")
    nv=${#runs[@]}
    env_ok=0
    for w in $(seq 1 120); do
      if scripts/envcheck.sh >> "$log"; then env_ok=1; break; fi
      sleep 30
    done
    for k in $(seq 0 $((nv - 1))); do
      read -r mode p ka <<< "${runs[$(( (k + r * (nv / 8 + 1)) % nv ))]}"
      case ${mode%%_ka*} in
        base) flags="" ;; fuse) flags="-fuse" ;; overlap) flags="-overlap" ;; opt) flags="-fuse -overlap" ;;
      esac
      kenv=(); [ "$ka" != - ] && kenv=(TSNE_OVERLAP_A="$ka")
      csv=$(env "${kenv[@]}" $threads=$p ./build/tsne_$VERSION "data/$g" -noref -t 5 $flags | grep '^csv,' || true)
      echo "$r,$VERSION,$mode,$g,$p,$(echo "$csv" | cut -d, -f10-16),$(echo "$csv" | awk -F, '{print $NF}'),$env_ok,$(date +%s)" >> "$out"
    done
    echo "round $r: $g done (env_ok=$env_ok, $(date +%H:%M:%S))" | tee -a "$log"
  done
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
