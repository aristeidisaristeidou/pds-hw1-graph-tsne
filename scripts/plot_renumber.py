#!/usr/bin/env python3
"""Πόσο κοστίζει η κακή αρίθμηση: το coPapersDBLP και το ίδιο γράφημα με τυχαία αναρίθμηση των κόμβων
(scripts/make_renumbered.py, synthR_coPapersDBLP), ανά φάση και p, βασικός τρόπος (φάση μετά φάση).

    python3 scripts/plot_renumber.py results/timings/threads_<ημ>_summary.csv [figures]
    PLOT_LANG=el ...   (ετικέτες στα ελληνικά)

Γράφει figures/renumber.pdf: ένα πάνελ ανά έκδοση· x = p, y = χρόνος της φάσης (ms, λογαριθμικός)·
συνεχής γραμμή η αρχική αρίθμηση, διακεκομμένη η τυχαία· χρώμα ανά φάση (ίδια με το
scripts/plot_threads.py). Τυπώνει και τον λόγο τυχαία / αρχική ανά φάση και p."""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

LANG = os.environ.get("PLOT_LANG", "en")
T = {"en": {"p": "threads p", "y": "time per phase (ms), phase by phase", "orig": "original numbering",
            "rand": "random renumbering", "beta": "P: β, p(j|i)", "sym": "P: symmetrize",
            "attr": "attraction", "build": "tree: build", "centers": "tree: centers", "walk": "tree: walk",
            "total": "total"},
     "el": {"p": "threads p", "y": "χρόνος ανά φάση (ms), φάση μετά φάση", "orig": "αρχική αρίθμηση",
            "rand": "τυχαία αναρίθμηση", "beta": "P: β, p(j|i)", "sym": "P: συμμετρικοποίηση",
            "attr": "έλξη", "build": "δέντρο: κατασκευή", "centers": "δέντρο: κέντρα", "walk": "δέντρο: walk",
            "total": "σύνολο"}}[LANG]
PHASES = ["beta", "sym", "attr", "build", "centers", "walk"]
PCOLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
NAME = {"openmp": "OpenMP", "cilk": "OpenCilk", "pthreads": "Pthreads"}
plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42})

S = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    if r["mode"] == "base" and r["graph"] in ("coPapersDBLP", "synthR_coPapersDBLP"):
        S[(r["graph"], r["version"])][int(r["p"])] = {k: float(r[k]) for k in PHASES + ["total"]}
out = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(out, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3))
for ax, v in zip(axes, ["openmp", "cilk", "pthreads"]):
    a, b = S.get(("coPapersDBLP", v)), S.get(("synthR_coPapersDBLP", v))
    if not a or not b:
        continue
    ps = sorted(set(a) & set(b))
    for ph, c in zip(PHASES, PCOLOR):
        ax.plot(ps, [a[p][ph] for p in ps], "-", color=c, lw=1.3, marker="o", ms=2.5)
        ax.plot(ps, [b[p][ph] for p in ps], "--", color=c, lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = [p for p in ps if p != 15]       # 15 και 16 θα έπεφταν το ένα πάνω στο άλλο
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(p) for p in ticks])
    ax.minorticks_off()
    ax.grid(color="#e5e5e5", lw=0.5)
    ax.set_title(f"coPapersDBLP, {NAME[v]}", pad=4)
    ax.set_xlabel(T["p"])
    if ax is axes[0]:
        ax.set_ylabel(T["y"])
    print(f"== {NAME[v]}: random / original, per phase")
    for p in ps:
        print(f"   p={p:2d} " + " ".join(f"{ph} {b[p][ph] / a[p][ph]:5.2f}" for ph in PHASES + ["total"]))
handles = [Line2D([], [], color=c, lw=1.3, label=T[ph]) for ph, c in zip(PHASES, PCOLOR)]
handles += [Line2D([], [], color="#333333", lw=1.3, ls="-", label=T["orig"]),
            Line2D([], [], color="#333333", lw=1.2, ls="--", label=T["rand"])]
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
suffix = "" if LANG == "en" else "_el"
fig.savefig(f"{out}/renumber{suffix}.pdf", bbox_inches="tight")
print(f"wrote {out}/renumber{suffix}.pdf")
