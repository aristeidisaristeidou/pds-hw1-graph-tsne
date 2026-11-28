#!/usr/bin/env bash
# sweep_threads.sh -- οι τελικές μετρήσεις (CLAUDE.md, «Δεν έγιναν», 4: εγκεκριμένο πλέγμα).
#
#   scripts/sweep_threads.sh              (από τη ρίζα του repository· ~1 ώρα)
#   START=5 scripts/sweep_threads.sh      συνέχεια από τον γύρο 5 (π.χ. μετά από διακοπή· γράφει στο
#                                         ίδιο csv, χωρίς να σβήσει τις γραμμές που υπάρχουν)
#   ONLY=synth scripts/sweep_threads.sh   μόνο τα συνθετικά (ONLY=real: μόνο τα τρία δοσμένα)
#   REAL=k49_norm_10NN ONLY=real DAY=... scripts/sweep_threads.sh   μόνο ένα από τα δοσμένα
#
# Οι τελικές μετρήσεις με τον κανόνα των δύο σταδίων (28/11, scripts/ci.py, scripts/final_runs.sh):
#   ROUNDS=10 FULL_ROUNDS=10 SYNTH_ROUNDS=10 DAY=X scripts/sweep_threads.sh             (1ο στάδιο)
#   python3 scripts/need_runs.py results/timings/threads_X.csv graph,version,mode,p total > need
#   START=11 ROUNDS=30 FULL_ROUNDS=30 SYNTH_ROUNDS=30 NEED=need DAY=X scripts/sweep_threads.sh
# Με NEED, στον γύρο r τρέχουν μόνο τα σημεία που χρειάζονται >= r εκτελέσεις, και σε κάθε γράφημα
# που έχει κάτι να τρέξει και το SENTINEL («seq base 1»): ένα σταθερό σημείο σε όλους τους γύρους,
# για να φαίνεται αν το μηχάνημα άλλαξε ανάμεσα στα δύο στάδια (ολίσθηση).
#   SYNTH="synthR_coPapersDBLP" ONLY=synth DAY=... scripts/sweep_threads.sh   άλλα συνθετικά
#
# Εκδόσεις: seq (gcc), seq_clang (η βάση του Cilk), openmp (GOMP_SPINCOUNT=3000000), cilk, pthreads.
# Δύο τρόποι (συμφωνήθηκε 26/11): base = φάση μετά φάση· opt = -fuse (ο κανόνας fuse_pays του
# kernels.h), και στα Pthreads και στο Cilk -fuse -overlap (στο Cilk από 27/11 βράδυ, σε κάθε p:
# src/cilk/overlap.c). Και τα σειριακά τρέχουν και με τους δύο (η βάση του speedup του opt είναι το
# σειριακό με -fuse).
# p = 1 2 3 4 6 8 10 12 14 15 16 24 32 για τις παράλληλες, 1 για τις σειριακές.
# Γραφήματα και γύροι: τα τρία δοσμένα 8 γύροι στα p = 14, 15, 16 (ο θόρυβος είναι εκεί) και 4 στα
# υπόλοιπα (και στα σειριακά)· τα δύο συνθετικά στα p = 1, 4, 8, 15, 16, 3 γύροι.
# Κάθε μέτρηση είναι μία διεργασία: -t 5 (προθέρμανση και 5 εκτελέσεις, διάμεσος) -noref. Ο θόρυβος
# είναι ανά διεργασία, γι' αυτό οι γύροι· σε κάθε γύρο η σειρά των μετρήσεων είναι μετατοπισμένη
# (περιστροφή κατά 1/8 της λίστας ανά γύρο), ώστε καμία παραλλαγή να μην είναι πάντα πρώτη.
# Μετά από κάθε μέτρηση με p > λογικά CPU (24, 32): αναμονή 1 s. Εύρημα της 28/11 (NOTES, «Εύρημα
# μέτρησης»): μια εκτέλεση με 1 thread αμέσως μετά από 32 threads είναι 10-25% πιο αργή για < 1 s, και
# στη σειρά της λίστας τα seq / p = 1 ακολουθούν το p = 32 (άγγιξε μόνο το k49, που τελειώνει σε 0,3 s).
# Πριν από κάθε γράφημα κάθε γύρου: scripts/envcheck.sh (φόρτος < 15%, Best performance, πρίζα,
# vmmemWSL High, όχι Modern Standby)· αν αποτύχει, αναμονή ανά 30 s ως 60 λεπτά, όλα στο log· αν
# μείνει κακό, η μέτρηση γίνεται και η στήλη env_ok γράφει 0.
#
# Γράφει results/timings/threads_<ημ/νία>.csv (μία γραμμή ανά διεργασία, οι διάμεσοι των φάσεων σε
# ms, όπως η γραμμή csv του driver, η ώρα σε δευτερόλεπτα από το 1970: έτσι φαίνεται αν μια
# μέτρηση κόπηκε από ύπνο, και η μέση τιμή του συνόλου μέσα στη διεργασία, γραμμή csvmean του
# driver) και .log. Ένα υπάρχον csv δεν ξαναγράφεται από την αρχή χωρίς FORCE=1. Σύνοψη:
# scripts/summarize_threads.py.
set -eu
START=${START:-1}
ROUNDS=${ROUNDS:-8}            # ο τελευταίος γύρος
FULL_ROUNDS=${FULL_ROUNDS:-4}  # ως εδώ τα δοσμένα με όλα τα p και τα σειριακά· μετά μόνο NOISYP
SYNTH_ROUNDS=${SYNTH_ROUNDS:-3}
NEED=${NEED:-}
SENTINEL=${SENTINEL:-seq base 1}
SYNTH=${SYNTH:-"synth1M_w synth1M_u"}   # τα συνθετικά (p = 1, 4, 8, 15, 16, 3 γύροι)· π.χ. και synthR_coPapersDBLP
ONLY=${ONLY:-all}
REAL=${REAL:-"k49_norm_10NN com-Amazon coPapersDBLP"}   # τα δοσμένα (8 γύροι)
NCPU=$(nproc)
VERSIONS=${VERSIONS:-openmp cilk pthreads}   # π.χ. VERSIONS=cilk SEQS=seq_clang: μόνο το Cilk και η βάση του
SEQS=${SEQS:-seq seq_clang}
make -s seq seq_clang openmp cilk pthreads
day=${DAY:-$(date +%Y-%m-%d)}
out=results/timings/threads_$day.csv
log=results/timings/threads_$day.log
HEADER="round,version,mode,graph,p,beta,sym,attr,build,centers,walk,grad,total,env_ok,time,mean"
if [ "$START" = 1 ] && [ "$ONLY" = all ]; then
  if [ -e "$out" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "$out exists (DAY=<other name>, START=<round> to continue, or FORCE=1)" >&2; exit 1
  fi
  echo "$HEADER" > "$out"
  : > "$log"
fi
[ -f "$out" ] || echo "$HEADER" > "$out"
declare -A NEEDN=()            # «γράφημα έκδοση τρόπος p» -> πόσες εκτελέσεις (scripts/need_runs.py)
if [ -n "$NEED" ]; then
  while read -r line; do NEEDN["${line% *}"]=${line##* }; done < "$NEED"
fi

ALLP="1 2 3 4 6 8 10 12 14 15 16 24 32"
NOISYP="14 15 16"
SYNTHP="1 4 8 15 16"

# Η λίστα των μετρήσεων ενός γραφήματος σε έναν γύρο: «έκδοση τρόπος p».
plan() {
  local ps=$1 seqs=$2
  local list=()
  for mode in base opt; do
    if [ "$seqs" = 1 ]; then for s in $SEQS; do list+=("$s $mode 1"); done; fi
    for v in $VERSIONS; do
      for p in $ps; do list+=("$v $mode $p"); done
    done
  done
  printf '%s\n' "${list[@]}"
}

envwait() {
  local ok=0
  for w in $(seq 1 120); do
    if scripts/envcheck.sh >> "$log"; then ok=1; break; fi
    sleep 30
  done
  echo $ok
}

measure() {   # round graph (στο stdout του: τίποτα· γράφει στο csv)
  local r=$1 g=$2 ps=$3 seqs=$4
  mapfile -t runs < <(plan "$ps" "$seqs")
  if [ -n "$NEED" ]; then      # 2ο στάδιο: μόνο ό,τι χρειάζεται >= r εκτελέσεις, και το SENTINEL
    local keep=() x
    for x in "${runs[@]}"; do
      if [ "${NEEDN["$g $x"]:-0}" -ge "$r" ] && [ "$x" != "$SENTINEL" ]; then keep+=("$x"); fi
    done
    if [ ${#keep[@]} -eq 0 ]; then return 0; fi
    runs=("$SENTINEL" "${keep[@]}")
  fi
  local nv=${#runs[@]} off=$(( (r - 1) * ${#runs[@]} / 8 ))
  local env_ok
  env_ok=$(envwait)
  for k in $(seq 0 $((nv - 1))); do
    read -r v mode p <<< "${runs[$(( (k + off) % nv ))]}"
    local flags=""
    if [ "$mode" = opt ]; then
      flags="-fuse"
      { [ "$v" = pthreads ] || [ "$v" = cilk ]; } && flags="-fuse -overlap"
    fi
    local res csv mean
    res=$(GOMP_SPINCOUNT=3000000 OMP_NUM_THREADS=$p CILK_NWORKERS=$p TSNE_THREADS=$p \
          "./build/tsne_$v" "data/$g" -noref -t 5 $flags | grep -E '^csv(mean)?,' || true)
    csv=$(echo "$res" | grep '^csv,' || true)
    mean=$(echo "$res" | grep '^csvmean,' | cut -d, -f2 || true)
    echo "$r,$v,$mode,$g,$p,$(echo "$csv" | cut -d, -f10-16),$(echo "$csv" | awk -F, '{print $NF}'),$env_ok,$(date +%s),$mean" >> "$out"
    if [ "$p" -gt "$NCPU" ]; then sleep 1; fi   # βλ. την επικεφαλίδα: όχι μικρό p αμέσως μετά
  done
  echo "round $r: $g done ($nv runs, env_ok=$env_ok, $(date +%H:%M:%S))" | tee -a "$log"
}

for r in $(seq "$START" "$ROUNDS"); do
  if [ "$ONLY" != synth ]; then
    for g in $REAL; do
      if [ "$r" -le "$FULL_ROUNDS" ]; then measure "$r" "$g" "$ALLP" 1; else measure "$r" "$g" "$NOISYP" 0; fi
    done
  fi
  if [ "$ONLY" != real ] && [ "$r" -le "$SYNTH_ROUNDS" ]; then
    for g in $SYNTH; do
      if [ -f "data/$g.mat" ]; then measure "$r" "$g" "$SYNTHP" 1; fi
    done
  fi
done
scripts/envcheck.sh >> "$log" || true
echo "wrote $out"
