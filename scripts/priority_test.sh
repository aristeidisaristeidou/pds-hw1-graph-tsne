#!/usr/bin/env bash
# priority_test.sh -- βοηθά στα 15-16 threads μια υψηλότερη προτεραιότητα ΜΕΣΑ στο WSL; Και το
# pinning (σημείο 14) εξαφανίζει τις «κακές» διεργασίες;
#
#   sudo ROUNDS=8 scripts/priority_test.sh   (από τη ρίζα του repository· ζητά τον κωδικό μία φορά)
#
# Γιατί sudo: μόνο ο root μπορεί να δώσει nice αρνητικό (μεγαλύτερη προτεραιότητα από τις άλλες
# διεργασίες του WSL, π.χ. τον server του VS Code). Τίποτα άλλο δεν τρέχει ως root: κάθε μέτρηση
# τρέχει ως ο κανονικός χρήστης (runuser) και κρατά μόνο το nice, που κληρονομείται.
#
# k49_norm_10NN και coPapersDBLP, p = 15 και 16, πέντε παραλλαγές: OpenMP και Pthreads με nice 0 και
# -10, και Pthreads με TSNE_PIN=1. Σε κάθε γύρο οι παραλλαγές τρέχουν με άλλη σειρά (περιστροφή),
# ώστε καμία να μην είναι πάντα πρώτη. -t 9 (9 εκτελέσεις μετά από προθέρμανση ανά διεργασία).
# Γράφει results/timings/priority_<ημερομηνία>[_<γύροι>r].csv.
set -eu
user=${SUDO_USER:?τρέξτε το με sudo}
rounds=${ROUNDS:-3}
out=results/timings/priority_$(date +%Y-%m-%d)${ROUNDS:+_${rounds}r}.csv
echo "ρεύμα (1 = στην πρίζα): $(cat /sys/class/power_supply/AC1/online 2>/dev/null || echo ?)"
runuser -u "$user" -- sh -c "echo round,nice,pin,version,graph,p,beta,sym,attr,build,centers,walk,grad > $out"
variants=("openmp 0 0" "openmp -10 0" "pthreads 0 0" "pthreads -10 0" "pthreads 0 1")
nv=${#variants[@]}
for r in $(seq 1 "$rounds"); do
  for g in k49_norm_10NN coPapersDBLP; do
    for p in 15 16; do
      for k in $(seq 0 $((nv - 1))); do
        read -r v n pin <<< "${variants[$(( (k + r) % nv ))]}"
        line=$(nice -n "$n" runuser -u "$user" -- env OMP_NUM_THREADS=$p TSNE_THREADS=$p TSNE_PIN=$pin \
                 ./build/tsne_$v data/$g -t 9 | grep '^csv,' | cut -d, -f10-16)
        runuser -u "$user" -- sh -c "echo $r,$n,$pin,$v,$g,$p,$line >> $out"
        echo "  γύρος $r/$rounds: $v $g p=$p nice=$n pin=$pin"
      done
    done
  done
done
echo "έτοιμο: $out"
