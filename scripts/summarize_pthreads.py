#!/usr/bin/env python3
"""Πίνακες από τα results/timings/pthreads_<μελέτη>_<ημ/νία>.csv (scripts/sweep_pthreads.sh).

    python3 scripts/summarize_pthreads.py results/timings/pthreads_wait_2026-11-27.csv

Για κάθε γράφημα, p και παραλλαγή, πάνω στις διεργασίες (γύρους): ο διάμεσος του συνόλου, το εύρος
(min-max), πόσες διεργασίες ήταν «κακές» (σύνολο > 1,25 x το 25ο εκατοστημόριο όλων των διεργασιών
του ίδιου γραφήματος και p), και ο διάμεσος της κατασκευής + κέντρων (οι φάσεις με τα περισσότερα
barriers). Στο τέλος κάθε (γράφημα, p): ποιες παραλλαγές είναι μέσα σε 5% από τον καλύτερο διάμεσο.
Αν υπάρχει στήλη total (ο συνολικός χρόνος, wall), αυτή είναι το σύνολο: με -overlap οι φάσεις
επικαλύπτονται και το άθροισμά τους δεν λέει τίποτα."""
import csv
import statistics as st
import sys
from collections import defaultdict

PH = ["beta", "sym", "attr", "build", "centers", "walk", "grad"]
rows = list(csv.DictReader(open(sys.argv[1])))
R = defaultdict(list)
order = []
for r in rows:
    if r["variant"] not in order:
        order.append(r["variant"])
    x = [float(r[k]) for k in PH]
    x.append(float(r["total"]) if r.get("total") else sum(x))
    R[(r["graph"], int(r["p"]), r["variant"])].append(x)
for g in ("k49_norm_10NN", "com-Amazon", "coPapersDBLP"):
    for p in sorted({int(r["p"]) for r in rows}):
        keys = [v for v in order if (g, p, v) in R]
        if not keys:
            continue
        alltot = sorted(x[7] for v in keys for x in R[(g, p, v)])
        ref = alltot[len(alltot) // 4]
        print(f"== {g} p={p} (ms)")
        med = {}
        for v in keys:
            L = R[(g, p, v)]
            tot = [x[7] for x in L]
            med[v] = st.median(tot)
            bad = sum(t > 1.25 * ref for t in tot)
            bc = st.median(x[3] + x[4] for x in L)
            print(f"   {v:22s} n={len(L)}  διάμεσος {med[v]:8.2f}  εύρος {min(tot):8.2f}-{max(tot):8.2f}"
                  f"  κακές {bad}/{len(L)}  κατασκ.+κέντρα {bc:6.2f}")
        best = min(med.values())
        print(f"   πλατό (≤ 5% από το καλύτερο): {', '.join(v for v in keys if med[v] <= 1.05 * best)}")
