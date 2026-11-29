#!/usr/bin/env python3
"""Σύγκριση των αποθηκευμένων αποτελεσμάτων με τις τιμές αναφοράς.

    python3 scripts/check_outputs.py [results/outputs] [άλλος_φάκελος]

Διαβάζει <dir>/<graph>.{beta,Fattr,Frep}.bin (doubles όπως στη μνήμη) και
<graph>.Z.txt για κάθε γράφημα που βρίσκει εκεί, και το data/<graph>-ref.mat. Με
δεύτερο φάκελο τυπώνει και πόσο απέχουν τα αποτελέσματά του από του πρώτου (δύο
εκδόσεις του κώδικα πρέπει να συμφωνούν).

Σφάλματα όπως στην εκφώνηση: beta max|x - ref|, Fattr και Frep
max|x - ref| / max|ref|, Z |Z - Zref| / Zref.
"""
import glob
import os
import sys

import h5py
import numpy as np


# Τα αποτελέσματα μιας έκδοσης για ένα γράφημα (ό,τι έγραψε η save_outputs).
def load(directory, graph):
    path = os.path.join(directory, graph)
    return {
        "beta": np.fromfile(path + ".beta.bin"),
        "Fattr": np.fromfile(path + ".Fattr.bin").reshape(-1, 2),
        "Frep": np.fromfile(path + ".Frep.bin").reshape(-1, 2),
        "Z": float(open(path + ".Z.txt").read()),
    }


# Οι τιμές αναφοράς. Τα .mat είναι v7.3 (HDF5), γι' αυτό h5py και όχι scipy.
def load_ref(graph):
    with h5py.File(f"data/{graph}-ref.mat", "r") as f:
        ref = {"beta": f["beta"][:].ravel(), "Z": float(f["Z"][:].ravel()[0])}
        for name in ("Fattr", "Frep"):
            a = f[name][:]
            ref[name] = a if a.shape[1] == 2 else a.T     # μία γραμμή ανά σημείο
    return ref


def errors(x, ref):
    return (
        np.abs(x["beta"] - ref["beta"]).max(),
        np.abs(x["Fattr"] - ref["Fattr"]).max() / np.abs(ref["Fattr"]).max(),
        np.abs(x["Frep"] - ref["Frep"]).max() / np.abs(ref["Frep"]).max(),
        abs(x["Z"] - ref["Z"]) / ref["Z"],
    )


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else "results/outputs"
    other = sys.argv[2] if len(sys.argv) > 2 else None
    # Μόνο όσα γραφήματα έχουν τιμές αναφοράς (τα συνθετικά δεν έχουν: εκεί ο έλεγχος είναι η συμφωνία
    # των εκδόσεων, scripts/agreement.py).
    graphs = sorted(g for g in (os.path.basename(p)[: -len(".Z.txt")]
                                for p in glob.glob(os.path.join(directory, "*.Z.txt")))
                    if os.path.exists(f"data/{g}-ref.mat"))
    if not graphs:
        sys.exit(f"no results in {directory}")
    print(f"{'graph':16s} {'against':10s} {'beta':>10s} {'Fattr':>10s} {'Frep':>10s} {'Z':>10s}")
    for graph in graphs:
        x = load(directory, graph)
        print(f"{graph:16s} {'reference':10s} " + " ".join(f"{e:10.2e}" for e in errors(x, load_ref(graph))))
        if other:
            print(f"{'':16s} {'other dir':10s} " + " ".join(f"{e:10.2e}" for e in errors(load(other, graph), x)))


if __name__ == "__main__":
    main()
