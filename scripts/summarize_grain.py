#!/usr/bin/env python3
"""Πίνακες από τα results/timings/grain_<graph>.csv (scripts/sweep_grain.sh).

    python3 scripts/summarize_grain.py [graph ...]

Για κάθε γράφημα, έκδοση και αριθμό threads: οι φάσεις που εξαρτώνται από το grain
(β, συμμετρικοποίηση, έλξη, walk) και το σύνολό τους, για κάθε grain. Κάθε τιμή είναι ο
διάμεσος των γύρων (κάθε γύρος: διάμεσος ολόκληρων εκτελέσεων). Στο τέλος κάθε πίνακα:
ποια grain είναι μέσα σε 5% από το καλύτερο σύνολο, δηλαδή το «πλατό»."""
import csv
import statistics as st
import sys
from collections import defaultdict

PHASES = ["P_cond_ms", "P_sym_ms", "attr_ms", "walk_ms"]
NAMES = ["β", "συμμ.", "έλξη", "walk"]


def order(g):
    # Τα grain σε αύξουσα σειρά, το «auto» στο τέλος.
    return (1, 0) if g == "auto" else (0, int(g))


def main():
    graphs = sys.argv[1:] or ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
    for graph in graphs:
        try:
            rows = list(csv.DictReader(open(f"results/timings/grain_{graph}.csv")))
        except FileNotFoundError:
            print(f"{graph}: δεν υπάρχουν αποτελέσματα")
            continue
        # (έκδοση, p, grain) -> λίστα από γύρους, ο καθένας μια λίστα με τις φάσεις
        runs = defaultdict(list)
        for r in rows:
            runs[(r["version"], int(r["p"]), r["grain"])].append([float(r[k]) for k in PHASES])
        print(f"== {graph}: n = {rows[0]['n']}, nnz = {rows[0]['nnz']}  (ms)")
        for version in ("openmp", "cilk"):
            for p in (8, 16):
                grains = sorted({g for (v, q, g) in runs if v == version and q == p}, key=order)
                if not grains:
                    continue
                print(f"  {version} p={p}:   grain " + "".join(f"{n:>8s}" for n in NAMES) + "   σύνολο")
                total = {}
                for g in grains:
                    R = runs[(version, p, g)]
                    med = [st.median(x[i] for x in R) for i in range(len(PHASES))]
                    total[g] = st.median(sum(x) for x in R)
                    print(f"  {'':16s}{g:>6s}" + "".join(f"{v:8.2f}" for v in med) + f"  {total[g]:8.2f}")
                best = min(total.values())
                plateau = [g for g in grains if total[g] <= 1.05 * best]
                print(f"  {'':16s}πλατό (≤ 5% από το καλύτερο): {', '.join(plateau)}")
        print()


if __name__ == "__main__":
    main()
