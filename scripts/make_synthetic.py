#!/usr/bin/env python3
"""Συνθετικά γραφήματα ~1 εκατ. κόμβων για το τεστ αντοχής (η εκφώνηση: «we may ask you to run a
couple more graphs of about a million nodes, weighted or not»).

    python3 scripts/make_synthetic.py            (από τη ρίζα του repository· ~1 λεπτό)

Γράφει στο data/ (δεν μπαίνουν στο git: ξαναφτιάχνονται ίδια, σταθερό seed):
  synth1M_w.mat, synth1M_w-Y0.mat   με βάρη: βαθμοί με «βαριά ουρά» (Chung-Lu, αναμενόμενοι
                                    βαθμοί ~ Pareto, μέσος ~20, μερικοί κόμβοι με βαθμό χιλιάδων),
                                    βάρη lognormal· σημεία σε 30 ομάδες Gauss, και 1% των σημείων
                                    σε 200 θέσεις, πολλά το καθένα (ίδια σημεία: το δέντρο πρέπει
                                    να σταματά στο βάθος D)
  synth1M_u.mat, synth1M_u-Y0.mat   χωρίς βάρη: τυχαίο γράφημα με μέσο βαθμό ~6, σημεία
                                    ομοιόμορφα σε τετράγωνο
Με --fusetest γράφει ΕΠΙΠΛΕΟΝ τα synthF_* (κανόνας της συγχώνευσης, βλ. παρακάτω· --fusetest-only: μόνο
αυτά, ~1 λεπτό). Με --l3test γράφει ΕΠΙΠΛΕΟΝ synth400k_u και synth650k_u (όπως το synth1M_u, με 400.000 και 650.000
κόμβους): για το πότε κερδίζει η συγχώνευση (-fuse), βλ. results/timings/fuse_l3_2026-11-27.txt.
Με --clustered γράφει ΕΠΙΠΛΕΟΝ synthC1 και synthC5 (βαριές γραμμές μαζεμένες, βλ. παρακάτω·
--clustered-only: μόνο αυτά).
Ίδια μορφή με τα δοσμένα: A συμμετρικός αραιός (MATLAB double sparse), διαγώνιος μηδέν· Y0 2 x n
(σε διάταξη MATLAB: x0, y0, x1, y1, ...)· u = 10, theta = 0.5. Δεν υπάρχει -ref.mat: ο driver
τρέχει με -noref, και οι εκδόσεις συγκρίνονται μεταξύ τους (scripts/check_outputs.py)."""
import sys

import numpy as np
import scipy.io
import scipy.sparse as sp

rng = np.random.default_rng(20261127)
N = 1_000_000


def symmetric(rows, cols, vals, n):
    """A + A^T χωρίς διαγώνιο· διπλές ακμές ενώνονται (το βάρος τους προστίθεται)."""
    keep = rows != cols
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    A = (A + A.T).tocsc()
    A.sum_duplicates()
    A.sort_indices()
    return A


def save(name, A, Y):
    scipy.io.savemat(f"data/{name}.mat", {"A": A, "label": np.zeros((A.shape[0], 1))},
                     do_compression=False)
    scipy.io.savemat(f"data/{name}-Y0.mat", {"Y0": np.ascontiguousarray(Y.T), "u": 10.0, "theta": 0.5},
                     do_compression=False)
    deg = np.diff(A.indptr)
    print(f"{name}: n = {A.shape[0]}, nnz = {A.nnz}, βαθμός μέσος {deg.mean():.1f}, "
          f"μέγιστος {deg.max()}, ελάχιστος {deg.min()}")


# ---- 4. (--fusetest) για τον κανόνα της συγχώνευσης στα λίγα threads (απόφαση Α, 27/11): τυχαία
# γραφήματα (άκρα ομοιόμορφα), ίδιο n, μέσος βαθμός d = 4 ... 64, με και χωρίς βάρη (lognormal),
# ώστε να φανεί ποια μεταβλητή αποφασίζει (p, βαθμός, βάρη). n = 200.000: 24n = 4,8 MB, χωράει
# στην L3 (ο πρώτος όρος του κανόνα ισχύει)· και n = 50.000 με d = 16 (η κλίμακα του k49). Ονόματα
# synthF_<n σε χιλιάδες>k_d<d>_<u|w>. Γρήγορο αν τα υπόλοιπα υπάρχουν ήδη: python3 ... --fusetest-only.
def random_graph(rng_, n, d, weighted):
    m = n * d // 2                                   # κάθε ακμή μετρά δύο φορές μετά το A + A^T
    rows = rng_.integers(0, n, m)
    cols = rng_.integers(0, n, m)
    vals = rng_.lognormal(0.0, 1.0, m) if weighted else np.ones(m)
    A = symmetric(rows, cols, vals, n)
    if not weighted:
        A.data[:] = 1.0                              # διπλές ακμές: πάλι βάρος 1
    return A


# ---- 5. (--clustered) βαριές γραμμές μαζεμένες σε μία περιοχή (27/11): για το πώς μοιράζονται οι
# βρόχοι του κλάδου A στα kA σκέλη της επικάλυψης στο Cilk (grain.h, capped_for). Οι πρώτοι h = frac*n
# κόμβοι: ακμές μόνο μεταξύ τους, βαθμός ~dh, με βάρη (lognormal: διχοτόμηση, ακριβό β)· οι υπόλοιποι:
# τυχαίες ακμές μεταξύ τους, βαθμός ~8, χωρίς βάρη (σχεδόν όλες ομοιόμορφες γραμμές: φθηνό β). Σχεδόν
# όλη η δουλειά του β είναι έτσι στις πρώτες γραμμές. synthC1: 1% των κόμβων (synthC1h: βαθμός x3) (μικρότερο από μία από τις
# 16 μονάδες ανά σκέλος: η δύσκολη περίπτωση για αυτές)· synthC5: 5% (~3 μονάδες). n = 500.000, σημεία
# ομοιόμορφα σε τετράγωνο. --clustered-only: μόνο αυτά.
def clustered_graph(rng_, n, frac, dh):
    h = int(n * frac)
    mh, ml = h * dh // 2, (n - h) * 8 // 2
    Ah = symmetric(rng_.integers(0, h, mh), rng_.integers(0, h, mh), rng_.lognormal(0.0, 1.0, mh), n)
    Al = symmetric(rng_.integers(h, n, ml), rng_.integers(h, n, ml), np.ones(ml), n)
    Al.data[:] = 1.0                                 # διπλές ακμές: πάλι βάρος 1 (ομοιόμορφες γραμμές)
    A = (Ah + Al).tocsc()                            # ξένα μεταξύ τους κομμάτια
    A.sort_indices()
    return A


if "--clustered" in sys.argv or "--clustered-only" in sys.argv:
    rng4 = np.random.default_rng(5)
    # και οι «h»: τριπλάσιος βαθμός στη βαριά περιοχή, ώστε ο κλάδος A να είναι συγκρίσιμος με τον R
    for name, frac, dh in [("synthC1", 0.01, 200), ("synthC5", 0.05, 100),
                           ("synthC1h", 0.01, 600), ("synthC5h", 0.05, 300)]:
        A = clustered_graph(rng4, 500_000, frac, dh)
        save(name, A, rng4.uniform(-60, 60, size=(500_000, 2)))
        nnz_h = A.indptr[int(500_000 * frac)]
        print(f"   οι πρώτοι {int(500_000 * frac)} κόμβοι ({frac:.0%}): {nnz_h / A.nnz:.0%} των μη μηδενικών")
    if "--clustered-only" in sys.argv:
        sys.exit(0)

if "--fusetest" in sys.argv or "--fusetest-only" in sys.argv:
    rng3 = np.random.default_rng(11)
    # (n, d, ποια): οι πρώτες έξι και με και χωρίς βάρη· μετά (δεύτερο μέρος της μελέτης) με βάρη και
    # d = 6, 7 (μη ομοιόμορφες γραμμές ~5-15% των μη μηδενικών: ανάμεσα στο d4 (0,8%) και στο d8 (28%)),
    # και χωρίς βάρη με n = 300k-500k (24n = 7,2-12 MB: πού είναι το όριο της L3 στα λίγα threads).
    sets = [(200_000, d, "uw") for d in (4, 8, 16, 32, 64)] + [(50_000, 16, "uw")]
    sets += [(200_000, 6, "w"), (200_000, 7, "w"), (300_000, 6, "u"), (400_000, 6, "u"), (500_000, 6, "u")]
    for n, d, kinds in sets:
        Y = rng3.uniform(-60, 60, size=(n, 2))
        for w in (False, True):
            if ("w" if w else "u") in kinds:
                save(f"synthF_{n // 1000}k_d{d}_{'w' if w else 'u'}", random_graph(rng3, n, d, w), Y)
    if "--fusetest-only" in sys.argv:
        sys.exit(0)

# ---- 1. Με βάρη, βαριά ουρά ----
w = (rng.pareto(2.1, N) + 1.0)            # αναμενόμενοι βαθμοί ~ Pareto (εκθέτης 3.1)
w *= 10.0 / w.mean()                       # μέσος ~20 μετά τη συμμετρικοποίηση (κάθε ακμή x2)
m = int(w.sum())
prob = w / w.sum()
rows = rng.choice(N, size=m, p=prob)
cols = rng.choice(N, size=m, p=prob)
vals = rng.lognormal(0.0, 1.0, size=m)
A = symmetric(rows, cols, vals, N)
centers = rng.uniform(-50, 50, size=(30, 2))
Y = centers[rng.integers(0, 30, N)] + rng.normal(0, 3.0, size=(N, 2))
dup = rng.choice(N, size=N // 100, replace=False)                 # 1% σε 200 κοινές θέσεις
Y[dup] = rng.uniform(-50, 50, size=(200, 2))[rng.integers(0, 200, dup.size)]
save("synth1M_w", A, Y)

# ---- 2. Χωρίς βάρη, μικρός ομοιόμορφος βαθμός ----
m = 3 * N
rows = rng.integers(0, N, m)
cols = rng.integers(0, N, m)
A = symmetric(rows, cols, np.ones(m), N)
A.data[:] = 1.0                            # διπλές ακμές: πάλι βάρος 1 (χωρίς βάρη)
Y = rng.uniform(-60, 60, size=(N, 2))
save("synth1M_u", A, Y)

# ---- 3. (--l3test) τυχαία χωρίς βάρη, 400.000 και 650.000 κόμβοι: 24n bytes = 9,6 / 15,6 MB ----
if "--l3test" in sys.argv:
    rng2 = np.random.default_rng(7)
    for n, name in [(400_000, "synth400k_u"), (650_000, "synth650k_u")]:
        m = 3 * n
        rows = rng2.integers(0, n, m)
        cols = rng2.integers(0, n, m)
        A = symmetric(rows, cols, np.ones(m), n)
        A.data[:] = 1.0
        save(name, A, rng2.uniform(-60, 60, size=(n, 2)))
