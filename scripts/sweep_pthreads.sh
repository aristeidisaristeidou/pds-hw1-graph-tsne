#!/usr/bin/env bash
# sweep_pthreads.sh -- οι μελέτες των σημείων 2, 3 και 14 του σχεδίου των Pthreads (CLAUDE.md).
#
#   scripts/sweep_pthreads.sh wait|grain|pin [γύροι]        (από τη ρίζα του repository)
#   BASE="TSNE_SPIN_US=100" scripts/sweep_pthreads.sh grain  (κοινή ρύθμιση για όλες τις παραλλαγές)
#
#   wait   σημείο 2: pthread_barrier, spin 0 / 10 / 100 / 1000 / 10000 μs (και 2 μs για p > 16,
#          η τιμή του κανόνα)
#   grain  σημείο 3: TSNE_GRAIN = 16 / 64 / rule / 1024
#   pin    σημείο 14: χωρίς και με TSNE_PIN
#   overlap σημείο 17: κανονικά, -fuse, και -fuse -overlap με TSNE_OVERLAP_A = 1 2 3 4 6 8
#          (p = 24, 32: 4 6 8)· η στήλη total είναι ο συνολικός χρόνος (wall)
# Μια παραλλαγή είναι «ΜΕΤΑΒΛΗΤΕΣ|ΣΗΜΑΙΕΣ», π.χ. «TSNE_OVERLAP_A=4|-fuse -overlap».
# 3 γραφήματα, p = 8 14 15 16 24 32. Κάθε μέτρηση είναι μία διεργασία (-t 5: προθέρμανση και 5
# εκτελέσεις, διάμεσος). Ο θόρυβος είναι ανά διεργασία, γι' αυτό πολλοί γύροι· σε κάθε γύρο οι
# παραλλαγές με άλλη σειρά (περιστροφή). Γράφει results/timings/pthreads_<μελέτη>_<ημ/νία>.csv.
set -eu
study=${1:?usage: scripts/sweep_pthreads.sh wait|grain|pin [rounds]}
rounds=${2:-5}
base=${BASE:-}
case $study in
  wait)  variants="TSNE_WAIT=pbarrier TSNE_SPIN_US=0 TSNE_SPIN_US=10 TSNE_SPIN_US=100 TSNE_SPIN_US=1000 TSNE_SPIN_US=10000" ;;
  grain) variants="TSNE_GRAIN=16 TSNE_GRAIN=64 TSNE_GRAIN=rule TSNE_GRAIN=1024" ;;
  pin)   variants="TSNE_PIN=0 TSNE_PIN=1" ;;
  overlap) variants="X=base| X=base|-fuse" ;;
  *)     echo "unknown study $study"; exit 1 ;;
esac
make -s pthreads
out=results/timings/pthreads_${study}_$(date +%Y-%m-%d).csv
echo "round,variant,base,graph,p,beta,sym,attr,build,centers,walk,grad,total" > "$out"
for r in $(seq 1 "$rounds"); do
  for g in k49_norm_10NN com-Amazon coPapersDBLP; do
    for p in 8 14 15 16 24 32; do
      vs=$variants
      if [ "$study" = wait ] && [ "$p" -gt 16 ]; then vs="$vs TSNE_SPIN_US=2"; fi
      read -r -a arr <<< "$vs"
      if [ "$study" = overlap ]; then
        ks="1 2 3 4 6 8"; [ "$p" -gt 16 ] && ks="4 6 8"
        arr=("X=base|" "X=base|-fuse")
        for k in $ks; do arr+=("TSNE_OVERLAP_A=$k|-fuse -overlap"); done
      fi
      nv=${#arr[@]}
      for k in $(seq 0 $((nv - 1))); do
        v=${arr[$(( (k + r) % nv ))]}
        venv=${v%%|*}; vflags=""; [ "$v" != "$venv" ] && vflags=${v#*|}
        csv=$(env $base "$venv" TSNE_THREADS="$p" ./build/tsne_pthreads "data/$g" -t 5 $vflags | grep '^csv,')
        line=$(echo "$csv" | cut -d, -f10-16)
        total=$(echo "$csv" | awk -F, '{print $NF}')
        echo "$r,\"$v\",\"$base\",$g,$p,$line,$total" >> "$out"
      done
    done
    echo "round $r/$rounds: $g done"
  done
done
echo "wrote $out"
