#!/usr/bin/env bash
# sweep_omp_wait.sh -- πόσο spin θέλει το OpenMP (περίπτωση Α: ό,τι βρέθηκε στα Pthreads, με τα
# μέσα του OpenMP). Η libgomp κάνει από προεπιλογή 300.000 γύρους spin (~4-5 ms εδώ, εκτίμηση)
# πριν κοιμηθεί, και σχεδόν κανέναν όταν τα threads είναι περισσότερα από τους πυρήνες.
#
#   scripts/sweep_omp_wait.sh [γύροι]      (από τη ρίζα του repository)
#
# p <= 16: προεπιλογή, GOMP_SPINCOUNT = 30000 / 3000000 / INFINITE, OMP_WAIT_POLICY=passive.
# p = 24, 32: προεπιλογή και passive (εκεί η libgomp αγνοεί μεγαλύτερο GOMP_SPINCOUNT).
# 3 γραφήματα, -t 5, σειρά των παραλλαγών με περιστροφή ανά γύρο.
# Γράφει results/timings/omp_wait_<ημ/νία>.csv (ίδιες στήλες με το sweep_pthreads.sh).
set -eu
rounds=${1:-4}
make -s openmp
out=results/timings/omp_wait_$(date +%Y-%m-%d).csv
echo "round,variant,base,graph,p,beta,sym,attr,build,centers,walk,grad" > "$out"
for r in $(seq 1 "$rounds"); do
  for g in k49_norm_10NN com-Amazon coPapersDBLP; do
    for p in 8 15 16 24 32; do
      if [ "$p" -le 16 ]; then
        vs="X=default GOMP_SPINCOUNT=30000 GOMP_SPINCOUNT=3000000 GOMP_SPINCOUNT=INFINITE OMP_WAIT_POLICY=passive"
      else
        vs="X=default OMP_WAIT_POLICY=passive"
      fi
      read -r -a arr <<< "$vs"
      nv=${#arr[@]}
      for k in $(seq 0 $((nv - 1))); do
        v=${arr[$(( (k + r) % nv ))]}
        line=$(env "$v" OMP_NUM_THREADS="$p" ./build/tsne_openmp "data/$g" -t 5 | grep '^csv,' | cut -d, -f10-16)
        echo "$r,$v,\"\",$g,$p,$line" >> "$out"
      done
    done
  done
done
echo "wrote $out"
