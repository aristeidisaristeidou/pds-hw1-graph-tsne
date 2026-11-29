#!/usr/bin/env python3
"""Πίνακας από το fuse_2026-11-26.csv (fuse_sweep.sh).

Για κάθε γράφημα, έκδοση και p: συμμετρικοποίηση + έλξη κανονικά (δύο περάσματα) και
συγχωνευμένα (ένα), η διαφορά τους, και τα σύνολα όλης της εκτέλεσης. Η διαφορά στο
σύνολο περιέχει και τον θόρυβο του δέντρου + walk, που δεν αλλάζουν."""
import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "fuse_2026-11-26.csv"
rows = list(csv.DictReader(open(path)))
data = {}
for r in rows:
    key = (r["graph"], r["version"], int(r["p"]))
    data.setdefault(key, {})[int(r["fused"])] = r

for g in ("k49_norm_10NN", "com-Amazon", "coPapersDBLP"):
    print(f"== {g} (ms)")
    print("  version  p   sym+attr: normal  fused   diff      total: normal  fused   diff   tree+walk+grad: normal fused")
    for v in ("omp", "cilk"):
        for (gg, vv, p), d in sorted(data.items(), key=lambda x: x[0][2]):
            if gg != g or vv != v or 0 not in d or 1 not in d:
                continue
            n, f = d[0], d[1]
            sa_n = float(n["sym_ms"]) + float(n["attr_ms"])
            sa_f = float(f["sym_ms"]) + float(f["attr_ms"])
            t_n, t_f = float(n["total_ms"]), float(f["total_ms"])
            tw_n, tw_f = float(n["tree_walk_grad_ms"]), float(f["tree_walk_grad_ms"])
            print(f"  {v:7s} {p:2d}   {sa_n:8.2f} {sa_f:7.2f} {100 * (sa_f / sa_n - 1):+6.1f}%"
                  f"   {t_n:8.2f} {t_f:7.2f} {100 * (t_f / t_n - 1):+6.1f}%   {tw_n:8.2f} {tw_f:7.2f}")
    print()
