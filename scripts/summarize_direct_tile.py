#!/usr/bin/env python3
"""Σύνοψη του results/timings/direct_tile_<ημ/νία>.csv (scripts/sweep_direct_tile.sh): το tiling του
ακριβούς O(n^2) σε κάθε έκδοση, p και n.

    python3 scripts/summarize_direct_tile.py results/timings/direct_tile_2026-11-27.csv

Για κάθε n, έκδοση, p: ο διάμεσος των γύρων του χρόνου του ακριβούς (ms) χωρίς tiling (tile 0) και
με τον κανόνα (rule = L1 / 128), ο λόγος τους με σημάδι ('+' ταχύτερο πέρα από τον θόρυβο: ο
χειρότερος γύρος με tiling κάτω από τον καλύτερο χωρίς· '-' πιο αργό πέρα από τον θόρυβο· '.' μέσα
στον θόρυβο), οι λόγοι των 128 και 512 προς τον κανόνα (ελέγχει τον κανόνα του C), και το speedup ως
προς το σειριακό του ίδιου τρόπου (seq, 1 thread· για το Cilk κι αυτό ως προς το seq gcc: το
crossover δεν χτίζεται για το seq_clang). Στο τέλος: σε πόσες περιπτώσεις ο κανόνας είναι πιο αργός
από το χωρίς tiling, ή από το 128 / 512, πέρα από τον θόρυβο."""
import csv
import statistics as st
import sys
from collections import defaultdict

R = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    R[(int(r["n"]), r["version"], int(r["p"]), r["tile"])].append(float(r["direct_ms"]))
TILES = ["0", "rule", "128", "512"]


def mark(a, b):
    """a έναντι b: '+' αν το a είναι ταχύτερο πέρα από τον θόρυβο, '-' αν πιο αργό, '.' αλλιώς."""
    return "+" if max(a) < min(b) else "-" if min(a) > max(b) else "."


worse = defaultdict(list)
for n in sorted({k[0] for k in R}):
    print(f"== n = {n}: exact sum, median of rounds (ms); speedup vs seq of the same tile mode")
    print(f"   {'version':9s} {'p':>3s} {'rounds':>6s} {'no tile':>9s} {'rule':>9s} {'rule/no':>8s} "
          f"{'128/rule':>9s} {'512/rule':>9s} {'sp no':>6s} {'sp rule':>7s}")
    for v in ["seq", "openmp", "cilk", "pthreads"]:
        for p in sorted({k[2] for k in R if k[0] == n and k[1] == v}):
            T = {t: R.get((n, v, p, t)) for t in TILES}
            if not T["0"] or not T["rule"]:
                continue
            m = {t: st.median(x) for t, x in T.items() if x}
            cells = f"{m['rule'] / m['0']:7.2f}{mark(T['rule'], T['0'])}"
            for t in ["128", "512"]:
                if T[t]:
                    cells += f" {m[t] / m['rule']:8.2f}{mark(T[t], T['rule'])}"
                    if mark(T[t], T["rule"]) == "+":
                        worse[f"rule slower than {t}"].append((n, v, p, m["rule"] / m[t]))
            if mark(T["rule"], T["0"]) == "-":
                worse["rule slower than no tiling"].append((n, v, p, m["rule"] / m["0"]))
            s0 = R.get((n, "seq", 1, "0"))
            s1 = R.get((n, "seq", 1, "rule"))
            sp0 = st.median(s0) / m["0"] if s0 else float("nan")
            sp1 = st.median(s1) / m["rule"] if s1 else float("nan")
            print(f"   {v:9s} {p:3d} {len(T['rule']):6d} {m['0']:9.2f} {m['rule']:9.2f} {cells} "
                  f"{sp0:6.2f} {sp1:7.2f}")
    print()

print("== beyond noise (worst round of one below the best round of the other)")
for k in ["rule slower than no tiling", "rule slower than 128", "rule slower than 512"]:
    L = worse.get(k, [])
    print(f"   {k:28s}: {len(L):3d}" + ("  " + ", ".join(f"n{n} {v} p{p} +{100 * (x - 1):.0f}%"
                                                         for n, v, p, x in L) if L else ""))
