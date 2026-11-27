#!/usr/bin/env python3
"""Σύγκριση των τρόπων της -fuse και των κανόνων επιλογής (27/11: επιλογές (1) και (3) του Α).

    python3 scripts/compare_layouts.py results/timings/fuse_study_2026-11-27_layout.csv

Τρόποι (TSNE_FUSE, kernels.h): never = δύο περάσματα, always = ένα πέρασμα (unif, Y χωριστά),
rec24 / rec32 = ένα πέρασμα με εγγραφές {x, y, unif} των 24 / 32 bytes (μαζί και το φτιάξιμό τους).
Μετρά η στήλη sym (συμμετρικοποίηση + έλξη: με -fuse ο driver τις γράφει μαζί).

1. Για κάθε γράφημα, έκδοση, p: ο χρόνος των δύο περασμάτων (ms) και ο λόγος κάθε άλλου τρόπου
   προς αυτόν, με σημάδι: '+' ταχύτερος πέρα από τον θόρυβο (και το χειρότερο ζεύγος γύρων < 1),
   '-' πιο αργός πέρα από τον θόρυβο, '.' μέσα στον θόρυβο.
2. Κάθε κανόνας εφαρμόζεται στα ίδια δεδομένα: μέση απόσταση από τον καλύτερο τρόπο, πόσες
   φορές διαλέγει κάτι πιο αργό από τα δύο περάσματα πέρα από τον θόρυβο (και πόσο), πόσες φορές
   αφήνει κέρδος πέρα από τον θόρυβο.
Τα n, nnz και τα μη μηδενικά των μη ομοιόμορφων γραμμών (nnz_nu) διαβάζονται από τα .mat (μία
γραμμή είναι ομοιόμορφη αν d <= u = 10 ή όλα της τα βάρη ίσα: kernels.h, prow_conditional)."""
import csv
import statistics as st
import sys
from collections import defaultdict

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

L3 = 16 * 1024 * 1024
MODES = ["never", "always", "rec24", "rec32"]


def graph_info(g):
    try:
        A = scipy.io.loadmat(f"data/{g}.mat")["A"].tocsc()
    except NotImplementedError:
        with h5py.File(f"data/{g}.mat", "r") as f:
            a = f["A"]
            n = len(a["jc"]) - 1
            A = sp.csc_matrix((a["data"][:], a["ir"][:], a["jc"][:]), shape=(n, n))
    d = np.diff(A.indptr)
    # μέγιστο και ελάχιστο βάρος κάθε γραμμής (για γραμμές με d = 0 το αποτέλεσμα δεν
    # χρησιμοποιείται: d > 10 είναι ψευδές)
    start = A.indptr[:-1].clip(max=len(A.data) - 1)
    mx = np.maximum.reduceat(A.data, start)
    mn = np.minimum.reduceat(A.data, start)
    nonuni = (d > 10) & (mx != mn)
    return A.shape[0], A.nnz, float(d[nonuni].sum())


R = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    if r["sym"] and r["env_ok"] == "1":
        R[(r["graph"], r["version"], r["variant"], int(r["p"]))].append(float(r["sym"]))
graphs = list(dict.fromkeys(k[0] for k in R))
ps = sorted({k[3] for k in R})
info = {g: graph_info(g) for g in graphs}


def W(g, p):
    n, nnz, nnz_nu = info[g]
    return 24.0 * n + (8.0 * nnz_nu + 8.0 * n * p if nnz_nu > 0 else 0.0)


def c(p):
    return 0.45 if p <= 3 else 0.60 if p <= 7 else 0.85


RULES = {
    "two passes always": lambda g, p: "never",
    "old rule (24n <= .85 L3, p >= 4)": lambda g, p: "always" if 24 * info[g][0] <= 0.85 * L3 and p >= 4 else "never",
    "(1) W <= c(p) L3": lambda g, p: "always" if W(g, p) <= c(p) * L3 else "never",
    "(3) rec24 everywhere": lambda g, p: "rec24",
    "(3) rec32 everywhere": lambda g, p: "rec32",
    "(3) rec24 if no non-uniform rows, else (1)":
        lambda g, p: "rec24" if info[g][2] == 0 else ("always" if W(g, p) <= c(p) * L3 else "never"),
    "(3) rec32 if no non-uniform rows, else (1)":
        lambda g, p: "rec32" if info[g][2] == 0 else ("always" if W(g, p) <= c(p) * L3 else "never"),
    "(1)+(3): (1) decides, fuse with rec24":
        lambda g, p: "rec24" if W(g, p) <= c(p) * L3 else "never",
}

print("== 1. ratio to two passes (sym + attraction), median of the rounds; + faster beyond noise, "
      "- slower, . noise")
print(f"{'graph':22s} {'ver':6s} {'p':>3s} {'two ms':>8s} " + " ".join(f"{m:>9s}" for m in MODES[1:]) + "  best")
for g in graphs:
    n, nnz, nnz_nu = info[g]
    for v in ["openmp", "cilk"]:
        for p in ps:
            b = R.get((g, v, "never", p))
            if not b:
                continue
            cells, best, bestt = [], "never", st.median(b)
            for m in MODES[1:]:
                a = R.get((g, v, m, p))
                r = st.median(a) / st.median(b)
                lo, hi = min(a) / max(b), max(a) / min(b)
                cells.append(f"{r:7.2f}{'+' if hi < 1 else '-' if lo > 1 else '.'}")
                if st.median(a) < bestt:
                    best, bestt = m, st.median(a)
            print(f"{g:22s} {v:6s} {p:3d} {st.median(b):8.2f} " + " ".join(f"{x:>9s}" for x in cells) + f"  {best}")
    print(f"{'':22s} n = {n}, nnz = {nnz}, nnz in non-uniform rows {nnz_nu / nnz:.1%}, 24n = {24 * n / 1e6:.1f} MB")

print("\n== 2. rules on the same data (all graphs, both versions, all p)")
for name, rule in RULES.items():
    loss, slow, miss = [], [], []
    for g in graphs:
        for v in ["openmp", "cilk"]:
            for p in ps:
                T = {m: R.get((g, v, m, p)) for m in MODES}
                if not all(T.values()):
                    continue
                med = {m: st.median(x) for m, x in T.items()}
                m = rule(g, p)
                loss.append(med[m] / min(med.values()) - 1)
                if m != "never" and min(T[m]) > max(T["never"]):
                    slow.append((g, v, p, med[m] / med["never"]))
                bm = min(med, key=med.get)
                if bm != m and max(T[bm]) < min(T[m]):
                    miss.append((g, v, p, med[bm] / med[m]))
    worst = max(slow, key=lambda x: x[3]) if slow else None
    print(f"  {name:45s} mean distance from best {100 * st.mean(loss):5.1f}%   slower than two passes: "
          f"{len(slow):3d}" + (f" (worst +{100 * (worst[3] - 1):.0f}%: {worst[0]} {worst[1]} p{worst[2]})" if worst else "")
          + f"   missed gain: {len(miss):3d}")
