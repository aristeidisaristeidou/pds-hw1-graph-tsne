#!/usr/bin/env python3
"""symblock_rule.py -- 27/11: τι θα έλεγε ο προτεινόμενος κανόνας του blocking (και ο κανόνας της
συγχώνευσης fuse_pays) για κάθε γράφημα, από τα αρχεία του, πριν γραφτεί κώδικας.

    python3 ../prototypes/symblock_rule.py data/<γράφημα> ...     (από τη ρίζα του repository)

Για κάθε γράφημα:
  - nnz_nu: τα μη μηδενικά των μη ομοιόμορφων γραμμών (d > u = 10 και όχι όλα τα βάρη ίσα: όπως η
    prow_conditional του kernels.h)·
  - λ: η τοπικότητα όπως τη μετρά σήμερα η graph_locality (32 ομάδες των 32 γραμμών, παράθυρο L2/24
    κόμβων, πάνω από την τύχη), σε όλα τα στοιχεία·
  - λ_nu: το ίδιο, μόνο στα στοιχεία (i, j) με μη ομοιόμορφη γραμμή j (μόνο αυτά διαβάζουν cond τυχαία)·
  - blocking: ναι αν 8·nnz_nu·(1 − λ_nu) > L3·
  - συγχώνευση (fuse_pays, kernels.h) στα p = 1, 4, 8, 15: W = 24n (+ 8 nnz_nu + 8np αν nnz_nu > 0),
    c(p) = 0,45 + 0,40 (p−1)/(NCPU−1) ως 0,85· ναι αν W ≤ c·L3 ή W·(1 − λ) ≤ c·L3."""
import sys

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp

L2, L3, NCPU, U = 524288, 16777216, 16, 10.0


def load(base):
    try:
        A = scipy.io.loadmat(f"{base}.mat")["A"].tocsc()
    except NotImplementedError:
        with h5py.File(f"{base}.mat", "r") as f:
            a = f["A"]
            n = len(a["jc"]) - 1
            A = sp.csc_matrix((a["data"][:], a["ir"][:], a["jc"][:]), shape=(n, n))
    A.sort_indices()
    return A


def locality(A, mask_col=None):
    """Όπως η graph_locality: 32 ομάδες των 32 γραμμών, ομοιόμορφα στο [0, n − 32]· στοιχεία με
    |j − i| <= w = L2/24 «κοντά»· αποτέλεσμα: κοντά/όλα − (2w+1)/n, όχι κάτω από 0. mask_col: μόνο
    τα στοιχεία με στήλη j όπου mask_col[j]."""
    n, w, groups, ln = A.shape[0], L2 // 24, 32, 32
    if n <= ln:
        return 0.0
    near = alln = 0
    for s in range(groups):
        first = (n - ln) * s // (groups - 1)
        for i in range(first, first + ln):
            js = A.indices[A.indptr[i]:A.indptr[i + 1]]
            if mask_col is not None:
                js = js[mask_col[js]]
            d = js.astype(np.int64) - i
            near += int(np.count_nonzero((d >= -w) & (d <= w)))
            alln += len(js)
    chance = (2 * w + 1) / n
    if alln == 0 or chance >= 1.0:
        return 0.0
    return max(0.0, near / alln - chance)


def c_of(p):
    return min(0.85, 0.45 + 0.40 * (p - 1) / (NCPU - 1))


print(f"{'graph':20s} {'n':>9s} {'nnz':>10s} {'nu%':>5s} {'λ':>5s} {'λ_nu':>5s} {'8nnz_nu(1-λ_nu)/L3':>19s} "
      f"{'blocking':>8s}   fuse p=1/4/8/15")
for base in sys.argv[1:]:
    A = load(base)
    n, nnz = A.shape[0], A.nnz
    d = np.diff(A.indptr)
    start = A.indptr[:-1].clip(max=max(len(A.data) - 1, 0))
    mx = np.maximum.reduceat(A.data, start) if nnz else np.zeros(n)
    mn = np.minimum.reduceat(A.data, start) if nnz else np.zeros(n)
    nonuni = (d > U) & (mx != mn)
    nnz_nu = int(d[nonuni].sum())
    lam = locality(A)
    lam_nu = locality(A, nonuni) if nnz_nu else 0.0
    x = 8.0 * nnz_nu * (1 - lam_nu) / L3
    fuse = []
    for p in (1, 4, 8, 15):
        W = 24.0 * n + (8.0 * nnz_nu + 8.0 * n * p if nnz_nu > 0 else 0.0)
        lim = c_of(p) * L3
        fuse.append("yes" if W <= lim or W * (1 - lam) <= lim else "no")
    name = base.split("/")[-1]
    print(f"{name:20s} {n:9d} {nnz:10d} {100 * nnz_nu / nnz:5.1f} {lam:5.2f} {lam_nu:5.2f} {x:19.2f} "
          f"{'YES' if x > 1 else 'no':>8s}   {'/'.join(fuse)}")
