#!/usr/bin/env python3
"""Σύγκριση των ενδιάμεσων αποτελεσμάτων δύο εκδόσεων (scripts/dump_stages.c): σε ποιο βήμα
γεννιέται η διαφορά, και για το cond σε ποιο σημείο κάθε γραμμής.

    python3 scripts/compare_stages.py <φάκελος A> <φάκελος B> data/<graph>

Για κάθε πίνακα: πόσες τιμές διαφέρουν και η μέγιστη σχετική διαφορά (max|a-b| / max|b|). Για το
cond, επιπλέον: πόσες γραμμές επηρεάζονται, και αν η διαφορά είναι στο «βαθμωτό υπόλοιπο» της
γραμμής (τα τελευταία d mod 4 στοιχεία, που ο διανυσματικός βρόχος της bisect_row αφήνει για
βαθμωτό κώδικα· src/common/bisect.c, VEC_SHORT = 4 στοιχεία μαζί στον clang).

Αποτέλεσμα 27/11, Cilk έναντι seq_clang στο k49_norm_10NN: beta ίδιο· cond 38.488 τιμές διαφέρουν
(<= 3,7e-16), σε 14.634 από τις 34.098 μη ομοιόμορφες γραμμές, ΚΑΜΙΑ με βαθμό πολλαπλάσιο του 4·
P και F_attr κληρονομούν τη διαφορά (2,0e-16, 7,8e-16)."""
import sys

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp


def column_pointers(base):
    """Οι αρχές των γραμμών (CSC του MATLAB = CSR του συμμετρικού A)."""
    try:
        return scipy.io.loadmat(base + ".mat")["A"].tocsc().indptr.astype(np.int64)
    except NotImplementedError:                      # .mat v7.3 (HDF5)
        with h5py.File(base + ".mat", "r") as f:
            return f["A"]["jc"][:].astype(np.int64)


a_dir, b_dir, base = sys.argv[1], sys.argv[2], sys.argv[3]
for name in ["beta", "unif", "cond", "P", "F"]:
    a = np.fromfile(f"{a_dir}/{name}.bin")
    b = np.fromfile(f"{b_dir}/{name}.bin")
    k = int((a != b).sum())
    rel = f", max rel {np.max(np.abs(a - b)) / np.max(np.abs(b)):.2e}" if k else ""
    print(f"{name:5s} {len(a):9d} values, {k} differ{rel}")

a = np.fromfile(f"{a_dir}/cond.bin")
b = np.fromfile(f"{b_dir}/cond.bin")
unif = np.fromfile(f"{a_dir}/unif.bin")
ptr = column_pointers(base)
deg = np.diff(ptr)
diff = np.nonzero(a != b)[0]
if len(diff):
    row = np.searchsorted(ptr, diff, side="right") - 1
    pos = diff - ptr[row]
    in_rem = pos >= (deg[row] // 4) * 4
    rows = np.unique(row)
    print(f"cond: {len(rows)} of {(unif == 0).sum()} non-uniform rows affected; "
          f"{in_rem.mean():.0%} of the differing values are in the scalar remainder")
    print(f"      affected rows with degree % 4 == 0: {(deg[rows] % 4 == 0).sum()} "
          f"(non-uniform rows with degree % 4 == 0: {((deg % 4 == 0) & (unif == 0)).sum()})")
