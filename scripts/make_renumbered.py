#!/usr/bin/env python3
"""Ένα δοσμένο γράφημα με τυχαία αναρίθμηση των κόμβων: ίδιο γράφημα (ίδιοι βαθμοί, ίδια βάρη,
ίδιο Y0 για κάθε κόμβο), αλλά χωρίς την τοπικότητα της αρχικής αρίθμησης (γείτονες με κοντινούς
αριθμούς). Για τη μελέτη της συγχώνευσης (27/11: η τοπικότητα αποφασίζει αν κερδίζει, βλ.
results/timings/fuse_study_2026-11-27_findings.txt) και για το «πόσο κοστίζει κακή αρίθμηση».

    python3 scripts/make_renumbered.py coPapersDBLP      (από τη ρίζα του repository· ~1-2 λεπτά)

Γράφει data/synthR_<graph>.mat και -Y0.mat (δεν μπαίνουν στο git: data/synth*). Δεν υπάρχει -ref.mat
(ο driver με -noref). Νέος αριθμός του παλιού κόμβου i: π(i), με σταθερό seed. Ο A' = Π A Π^T έχει
στη θέση (π(i), π(j)) ό,τι ο A στην (i, j)· το Y0' στη στήλη π(i) ό,τι το Y0 στη στήλη i."""
import sys

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp


def load_A(base):
    try:
        return scipy.io.loadmat(base + ".mat")["A"].tocsc()
    except NotImplementedError:                      # .mat v7.3 (HDF5)
        with h5py.File(base + ".mat", "r") as f:
            g = f["A"]
            n = len(g["jc"]) - 1
            return sp.csc_matrix((g["data"][:], g["ir"][:], g["jc"][:]), shape=(n, n))


def load_state(base):
    try:
        m = scipy.io.loadmat(base + "-Y0.mat")
        return m["Y0"], float(np.ravel(m["u"])[0]), float(np.ravel(m["theta"])[0])
    except NotImplementedError:
        with h5py.File(base + "-Y0.mat", "r") as f:
            Y = f["Y0"][:]                           # h5py: μεταφορά του MATLAB (n x 2)
            return Y.T, float(np.ravel(f["u"][:])[0]), float(np.ravel(f["theta"][:])[0])


name = sys.argv[1]
base = f"data/{name}"
A = load_A(base)
Y0, u, theta = load_state(base)                      # 2 x n
n = A.shape[0]
assert Y0.shape == (2, n), Y0.shape
perm = np.random.default_rng(20261127).permutation(n)   # perm[i] = ο νέος αριθμός του i
inv = np.empty(n, dtype=np.int64)
inv[perm] = np.arange(n)                             # inv[νέος] = παλιός
A2 = A[inv][:, inv].tocsc()                          # A2[a, b] = A[inv[a], inv[b]]
A2.sort_indices()
Y2 = np.ascontiguousarray(Y0[:, inv])
scipy.io.savemat(f"data/synthR_{name}.mat", {"A": A2, "label": np.zeros((n, 1))}, do_compression=False)
scipy.io.savemat(f"data/synthR_{name}-Y0.mat", {"Y0": Y2, "u": u, "theta": theta}, do_compression=False)
deg = np.diff(A2.indptr)
print(f"synthR_{name}: n = {n}, nnz = {A2.nnz}, βαθμός μέσος {deg.mean():.1f}, μέγιστος {deg.max()}")
