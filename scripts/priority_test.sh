#!/usr/bin/env bash
# priority_test.sh -- βοηθά στα 15-16 threads μια υψηλότερη προτεραιότητα ΜΕΣΑ στο WSL;
#
#   sudo scripts/priority_test.sh        (από τη ρίζα του repository· ζητά τον κωδικό μία φορά)
#
# Γιατί sudo: μόνο ο root μπορεί να δώσει nice αρνητικό (μεγαλύτερη προτεραιότητα από τις άλλες
# διεργασίες του WSL, π.χ. τον server του VS Code). Τίποτα άλλο δεν τρέχει ως root: κάθε μέτρηση
# τρέχει ως ο κανονικός χρήστης (runuser) και κρατά μόνο το nice, που κληρονομείται.
#
# OpenMP και Pthreads, k49_norm_10NN και coPapersDBLP, p = 15 και 16, nice 0 και -10 εναλλάξ (και
# με εναλλασσόμενη σειρά από γύρο σε γύρο), 3 γύροι, -t 9. Γράφει results/timings/priority_<ημ/νία>.csv.
set -eu
user=${SUDO_USER:?τρέξτε το με sudo}
out=results/timings/priority_$(date +%Y-%m-%d).csv
echo "ρεύμα (1 = στην πρίζα): $(cat /sys/class/power_supply/AC1/online 2>/dev/null || echo ?)"
runuser -u "$user" -- sh -c "echo round,nice,version,graph,p,beta,sym,attr,build,centers,walk,grad > $out"
for r in 1 2 3; do
  if [ $((r % 2)) -eq 1 ]; then order="0 -10"; else order="-10 0"; fi
  for g in k49_norm_10NN coPapersDBLP; do
    for p in 15 16; do
      for v in openmp pthreads; do
        for n in $order; do
          line=$(nice -n "$n" runuser -u "$user" -- env OMP_NUM_THREADS=$p TSNE_THREADS=$p \
                   ./build/tsne_$v data/$g -t 9 | grep '^csv,' | cut -d, -f10-16)
          runuser -u "$user" -- sh -c "echo $r,$n,$v,$g,$p,$line >> $out"
          echo "  γύρος $r: $v $g p=$p nice=$n"
        done
      done
    done
  done
done
echo "έτοιμο: $out"
