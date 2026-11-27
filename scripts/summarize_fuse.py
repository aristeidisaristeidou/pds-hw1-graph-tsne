#!/usr/bin/env python3
"""Σύνοψη της μελέτης της συγχώνευσης (results/timings/fuse_study_<ημ>.csv, scripts/sweep_fuse.sh).

    python3 scripts/summarize_fuse.py results/timings/fuse_study_2026-11-27.csv

Για κάθε γράφημα, έκδοση και p: ο λόγος (διάμεσος συμμ.+έλξη με ένα πέρασμα) / (διάμεσος με δύο
περάσματα). < 1: κερδίζει η συγχώνευση. Σημάδι: '+' κερδίζει πέρα από τον θόρυβο (και το
χειρότερο ζεύγος γύρων, max(ένα) / min(δύο), < 1), '-' χάνει πέρα από τον θόρυβο (και το καλύτερο
ζεύγος > 1), '.' μέσα στον θόρυβο. Σε παρένθεση ο χρόνος με δύο περάσματα (ms). Τα συνθετικά:
synthF_<n σε χιλιάδες>k_d<μέσος βαθμός>_<u χωρίς βάρη | w με βάρη>."""
import csv
import statistics as st
import sys
from collections import defaultdict

R = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    if r["sym"] and r["env_ok"] == "1":
        R[(r["graph"], r["version"], r["variant"], int(r["p"]))].append(float(r["sym"]))

def order(g):
    """Τα συνθετικά πρώτα, κατά n και μετά κατά βαθμό (όχι αλφαβητικά: d4 πριν από το d16)."""
    import re
    m = re.match(r"synthF_(\d+)k_d(\d+)_(\w)", g)
    return (0, -int(m.group(1)), int(m.group(2)), m.group(3)) if m else (1, 0, 0, g)


graphs = sorted({k[0] for k in R}, key=order)
ps = sorted({k[3] for k in R})
print("ratio fused / two passes of (symmetrize + attraction), median of the rounds; "
      "+ fused wins beyond noise, - loses, . noise")
print(f"{'graph':22s} {'version':7s} " + " ".join(f"{'p=' + str(p):>15s}" for p in ps))
for g in graphs:
    for v in ["openmp", "cilk"]:
        cells = []
        for p in ps:
            a, b = R.get((g, v, "always", p)), R.get((g, v, "never", p))
            if not a or not b:
                cells.append(f"{'':>15s}")
                continue
            ratio = st.median(a) / st.median(b)
            lo, hi = min(a) / max(b), max(a) / min(b)
            mark = "+" if hi < 1 else "-" if lo > 1 else "."
            cells.append(f"{ratio:5.2f}{mark} ({st.median(b):6.1f})".rjust(15))
        print(f"{g:22s} {v:7s} " + " ".join(cells))
