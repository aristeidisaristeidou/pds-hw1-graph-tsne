#!/usr/bin/env python3
"""Η προαιρετική εικόνα της εκφώνησης: τα σημεία πριν (Y0) και μετά από τις επαναλήψεις του scripts/embed.c,
χρωματισμένα με το label του γραφήματος.

    python3 scripts/plot_embedding.py <graph> <Y.bin> [figures] [--iters N]

Γράφει figures/embedding_<graph>.png (300 dpi) και
τυπώνει ένα μέτρο για το αν «νησιά = labels»: για κάθε σημείο με label, τι ποσοστό από τους 10
πλησιέστερους γείτονές του στο επίπεδο έχει το ίδιο label (τα σημεία χωρίς label, 0 στο com-Amazon, δεν
μετρούν). Αυτό το μέτρο είναι δικό μας, για έλεγχο· δεν το ζητά η εκφώνηση.

Χρώματα: τα labels εδώ δεν διαβάζονται ένα-ένα (49 κλάσεις στο k49, ~1.400 κοινότητες στο com-Amazon),
άρα δεν υπάρχει υπόμνημα· τα χρώματα δείχνουν μόνο ότι τα σημεία του ίδιου label μαζεύονται σε νησιά,
όπως στο σχήμα της εκφώνησης. Παλέτα 60 χρωμάτων (tab20, tab20b, tab20c), με τη σειρά του label.
Χωρίς label: ανοιχτό γκρι, από κάτω. Τα αρχεία .mat είναι v7.3 (HDF5): h5py, όπως παντού στο repo."""
import os
import sys

import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
iters = None
if "--iters" in sys.argv:
    iters = sys.argv[sys.argv.index("--iters") + 1]
    args = [a for a in args if a != iters]
graph, ybin = args[0], args[1]
out = args[2] if len(args) > 2 else "figures"
os.makedirs(out, exist_ok=True)

Y0 = h5py.File(f"data/{graph}-Y0.mat", "r")["Y0"][()]          # (n, 2): το h5py δίνει τον ανάστροφο
n = Y0.shape[0]
Y = np.fromfile(ybin, dtype=np.float64).reshape(n, 2)           # 2n doubles, (x, y) ανά σημείο
mat = h5py.File(f"data/{graph}.mat", "r")
label = mat["label"][()].ravel().astype(np.int64) if "label" in mat else np.zeros(n, np.int64)
# k49: κλάσεις 0-48, όλες πραγματικές. com-Amazon: 0 = σε καμία κοινότητα. coPapersDBLP: το label υπάρχει
# αλλά είναι παντού 0, δηλαδή χωρίς label (αλλιώς το μέτρο θα έβγαινε 100% χωρίς νόημα).
if len(np.unique(label)) <= 1:
    has = np.zeros(n, bool)
elif graph == "com-Amazon":
    has = label > 0
else:
    has = np.ones(n, bool)


def knn_agreement(P, k=10):
    """Ποσοστό των k πλησιέστερων γειτόνων (στο επίπεδο, μόνο ανάμεσα σε σημεία με label) με ίδιο label."""
    idx = np.flatnonzero(has)
    if len(idx) == 0:
        return float("nan")
    tree = cKDTree(P[idx])
    _, nb = tree.query(P[idx], k=k + 1)                         # ο πρώτος είναι το ίδιο το σημείο
    lab = label[idx]
    return float((lab[nb[:, 1:]] == lab[:, None]).mean())


a0, a1 = knn_agreement(Y0), knn_agreement(Y)
print(f"{graph}: points with a label {int(has.sum())} of {n}; "
      f"same label among 10 nearest neighbours: Y0 {a0:.3f}, after {a1:.3f}")

pal = np.vstack([plt.get_cmap(c)(np.arange(20)) for c in ("tab20", "tab20b", "tab20c")])
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4))
# Μέγεθος κουκκίδας ανάλογα με το n. snap=False: αλλιώς το matplotlib «κουμπώνει» τις πολύ μικρές
# κουκκίδες στα pixel, και με ~500 χιλ. σημεία ολόκληρες σειρές pixel μένουν άδειες: ψεύτικες οριζόντιες
# λωρίδες (29/11, coPapersDBLP· το προφίλ πυκνότητας του Y0 δεν έχει κενά). Ημιδιαφάνεια για τα πυκνά.
s = 0.6 if n < 100_000 else 0.25
alpha = 1.0 if n < 100_000 else 0.35
after = f"after {iters} more iterations (ours)" if iters else "after the iterations (ours)"
for ax, P, title, agr in [(axes[0], Y0, "$Y_0$ (given)", a0), (axes[1], Y, after, a1)]:
    rest = ~has
    if rest.any():
        ax.scatter(P[rest, 0], P[rest, 1], s=s, c="#d0d0d0" if has.any() else "#555555",
                   alpha=alpha, linewidths=0, rasterized=True, snap=False)
    if has.any():
        # com-Amazon: μόνο το 5% έχει κοινότητα (~12 κόμβοι η καθεμία)· μεγαλύτερες κουκκίδες, πάνω από τα γκρι
        ax.scatter(P[has, 0], P[has, 1], s=2.0 if graph == "com-Amazon" else s,
                   c=pal[label[has] % len(pal)], linewidths=0, rasterized=True, snap=False)
    ax.set_title(title if np.isnan(agr) else f"{title}\nsame label in 10-NN: {agr:.0%}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
# PNG και όχι PDF (29/11): στο PDF τα σημεία μπαίνουν ως εικόνα με χωριστή μάσκα διαφάνειας, και ο
# αναγνώστης (poppler) τη μίκραινε με ψεύτικες οριζόντιες λευκές λωρίδες στο coPapersDBLP· το PNG από τα
# ίδια σημεία δεν τις έχει, ούτε το 2Δ ιστόγραμμα πυκνότητας του Y0.
fig.savefig(f"{out}/embedding_{graph}.png", dpi=300, bbox_inches="tight")
print(f"wrote {out}/embedding_{graph}.png")
