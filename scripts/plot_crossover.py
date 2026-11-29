#!/usr/bin/env python3
"""Γράφημα για το «κάτω από ποιο n κερδίζει το ακριβές» (scripts/sweep_crossover.sh).

    python3 scripts/plot_crossover.py results/timings/crossover_<ημ>.csv [figures]
    PLOT_LANG=el ...    (ετικέτες στα ελληνικά)

Γράφει figures/crossover.pdf: ο λόγος χρόνος ακριβούς / χρόνος Barnes-Hut (κατασκευή + κέντρα +
walk) ως προς n (τα πρώτα n σημεία του k49_norm_10NN), διάμεσος πάνω στους γύρους. Κάτω από το 1
κερδίζει το ακριβές. Συνεχής γραμμή 1 thread, διακεκομμένη 15 threads· γκρι το σειριακό. Ίδια
χρώματα με το scripts/plot_threads.py. Μια ανοιχτή πορτοκαλί λωρίδα δείχνει πού οι γραμμές περνούν
το 1 (σχόλιο του χρήστη, 29/11): τα όρια είναι το μικρότερο και το μεγαλύτερο σημείο τομής του
crossover_<ημ>.txt (scripts/summarize_crossover.py), άρα σχήμα και κείμενο δεν διαφωνούν ποτέ."""
import csv
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

LANG = os.environ.get("PLOT_LANG", "en")
TX = {"en": ("n (first n points of k49_norm_10NN)", "exact time / Barnes-Hut time", "exact faster",
             "1 thread", "15 threads", "seq (gcc)", "crossover"),
      "el": ("n (τα πρώτα n σημεία του k49_norm_10NN)", "ακριβές / Barnes-Hut (χρόνος)",
             "ταχύτερο το ακριβές", "1 thread", "15 threads", "σειριακό (gcc)", "σημείο τομής")}[LANG]
COLOR = {"seq": "#666666", "openmp": "#257de0", "cilk": "#f47230", "pthreads": "#00b894"}
NAME = {"seq": TX[5], "openmp": "OpenMP", "cilk": "OpenCilk", "pthreads": "Pthreads"}

# Τελικό μέγεθος, χωρίς σμίκρυνση στο report (29/11: πριν 3,4 x 2,4 στο ~85%, γράμματα ~7pt· μισό πλάτος,
# δίπλα του ο πίνακας της πρόβλεψης). 3,55 ίντσες = το 0,49 του πλάτους του κειμένου με margins 1,3 cm.
plt.rcParams.update({"font.size": 8.5, "legend.fontsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "pdf.fonttype": 42})

D = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(sys.argv[1])):
    D[(r["version"], int(r["p"]))][int(r["n"])].append(float(r["direct_over_bh"]))
out = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(out, exist_ok=True)

fig, ax = plt.subplots(figsize=(3.55, 2.3))
for (v, p), d in sorted(D.items()):
    ns = sorted(d)
    ax.plot(ns, [st.median(d[n]) for n in ns], "-" if p == 1 else "--", color=COLOR[v],
            lw=1.3, marker="o" if p == 1 else None, ms=2.2, zorder=3)
ax.axhline(1.0, color="#333333", lw=0.8, zorder=2)
# Η λωρίδα του crossover· ως τη μέση του ύψους, για να μην περνά πίσω από το υπόμνημα (πάνω αριστερά).
txt = sys.argv[1].replace(".csv", ".txt")
if os.path.exists(txt):
    import re
    xs = [int(m) for m in re.findall(r"crossover n ≈ \[(\d+)\]", open(txt).read())]
    if xs:
        lo, hi = min(xs), max(xs)
        ax.axvspan(lo, hi, ymin=0, ymax=0.6, color="#fbe3c6", zorder=1, lw=0)
        ax.annotate(f"{TX[6]}\nn = {lo:,}–{hi:,}", xy=(hi, 1.0), xytext=(hi * 1.35, 0.42), fontsize=7,
                    color="#444444", va="center", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
ax.axhspan(ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0.1, 1.0, color="#f2f2f2", zorder=0)
ax.text(30000, 0.13, TX[2], fontsize=7.5, color="#444444", ha="right")   # κάτω δεξιά: εκεί η γκρι περιοχή είναι άδεια
ax.set_xscale("log")
ax.set_yscale("log")
# αριθμοί στον άξονα y στα 1-2-5 (όχι μόνο 0,1 / 1 / 10), για να διαβάζεται ο λόγος
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402
ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.grid(color="#e5e5e5", lw=0.5, zorder=0)
ax.set_xlabel(TX[0])
ax.set_ylabel(TX[1])
handles = [Line2D([], [], color=c, lw=1.3, label=NAME[v]) for v, c in COLOR.items()]
handles += [Line2D([], [], color="#333333", lw=1.3, ls="-", label=TX[3]),
            Line2D([], [], color="#333333", lw=1.3, ls="--", label=TX[4])]
ax.legend(handles=handles, frameon=False, loc="upper left", ncol=2)
fig.tight_layout()
suffix = "" if LANG == "en" else "_el"
fig.savefig(f"{out}/crossover{suffix}.pdf", bbox_inches="tight")
print(f"wrote {out}/crossover{suffix}.pdf")
