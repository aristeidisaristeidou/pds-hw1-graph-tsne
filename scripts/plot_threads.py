#!/usr/bin/env python3
"""Τα γραφήματα των τελικών μετρήσεων (CLAUDE.md, «Δεν έγιναν», 4: μορφή που συμφωνήθηκε 26/11).

    python3 scripts/summarize_threads.py results/timings/threads_<ημ>.csv \
        --csv results/timings/threads_<ημ>_summary.csv
    python3 scripts/plot_threads.py results/timings/threads_<ημ>_summary.csv [figures]
    PLOT_LANG=el python3 scripts/plot_threads.py ...      (ετικέτες στα ελληνικά· προεπιλογή en)

Από τον πίνακα της σύνοψης (διάμεσοι πάνω στις διεργασίες) γράφει στο figures/:
  total.pdf        απόλυτος συνολικός χρόνος (wall) ως προς p, όλες οι εκδόσεις (με τις κάθετες μπάρες
                   του 95% διαστήματος του διαμέσου, όταν η σύνοψη το έχει)· συνεχής γραμμή ο
                   βασικός τρόπος (φάση μετά φάση), διακεκομμένη ο βελτιστοποιημένος (-fuse, και
                   στα Pthreads -overlap)· τα σειριακά ως οριζόντιες γκρι γραμμές.
  speedup.pdf      speedup κάθε έκδοσης ως προς το σειριακό του ίδιου compiler και του ίδιου τρόπου
                   (OpenMP, Pthreads / seq gcc· Cilk / seq clang), ίδιες γραμμές.
  phases_<έκδ>.pdf οι φάσεις ως προς p, μόνο βασικός τρόπος (οι χρόνοι ανά φάση της εκφώνησης).
  *_synth.pdf      τα ίδια για τα δύο συνθετικά γραφήματα (p = 1, 4, 8, 15, 16).
Ένα πάνελ ανά γράφημα. Οι κάθετες γκρι γραμμές: 8 φυσικοί πυρήνες, 16 λογικοί (SMT).

Χρώματα: οι τρεις πρώτες θέσεις της προεπιλεγμένης κατηγορικής παλέτας του dataviz skill
(μπλε, πορτοκαλί, aqua: ελεγμένες για όλα τα ζεύγη, και για αχρωματοψίες). Το πορτοκαλί και το
aqua έχουν χαμηλή αντίθεση στο λευκό, γι' αυτό κάθε γραμμή έχει και ετικέτα στο τέλος της, και τα
νούμερα υπάρχουν σε πίνακα (η σύνοψη). Το χρώμα ακολουθεί την έκδοση σε όλα τα γραφήματα."""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

LANG = os.environ.get("PLOT_LANG", "en")
T = {
    "en": {"p": "threads p", "total": "total time (ms)", "speedup": "speedup",
           "base": "phase by phase", "opt": "optimized (-fuse; OpenCilk, Pthreads also -overlap)",
           "seq_gcc": "seq (gcc)", "seq_clang": "seq (clang)", "ideal": "linear (= p)",
           "phases": "time per phase (ms), phase by phase",
           "beta": "P: β, p(j|i)", "sym": "P: symmetrize", "attr": "attraction",
           "build": "tree: build", "centers": "tree: centers", "walk": "tree: walk",
           "cores": "8 cores", "lcpu": "16 logical"},
    "el": {"p": "threads p", "total": "συνολικός χρόνος (ms)", "speedup": "speedup",
           "base": "φάση μετά φάση", "opt": "βελτιστοποιημένος (-fuse· OpenCilk, Pthreads και -overlap)",
           "seq_gcc": "σειριακό (gcc)", "seq_clang": "σειριακό (clang)", "ideal": "γραμμικό (= p)",
           "phases": "χρόνος ανά φάση (ms), φάση μετά φάση",
           "beta": "P: β, p(j|i)", "sym": "P: συμμετρικοποίηση", "attr": "έλξη",
           "build": "δέντρο: κατασκευή", "centers": "δέντρο: κέντρα", "walk": "δέντρο: walk",
           "cores": "8 πυρήνες", "lcpu": "16 λογικοί"},
}[LANG]

COLOR = {"openmp": "#257de0", "cilk": "#f47230", "pthreads": "#00b894"}
NAME = {"openmp": "OpenMP", "cilk": "OpenCilk", "pthreads": "Pthreads"}
GRAY = "#666666"
GRID = "#e5e5e5"
# Οι φάσεις: έξι χρώματα της ίδιας παλέτας, με τη σειρά της (θέσεις 1-6).
PHASES = ["beta", "sym", "attr", "build", "centers", "walk"]
PCOLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
REAL = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
SYNTH = ["synth1M_w", "synth1M_u"]

# Μέγεθος: κάθε πάνελ PANEL_W x PANEL_H ίντσες· τρία πάνελ = 6,9 ίντσες, όσο το πλάτος του κειμένου στο
# report (A4, margins 1,7 cm). Τα γραφήματα φτιάχνονται στο τελικό τους μέγεθος και μπαίνουν χωρίς
# σμίκρυνση, ώστε τα γράμματα να μένουν 8-9pt (29/11: πριν, 2,3 x 2,3 και σμίκρυνση στο 86%, ~7pt).
PANEL_W, PANEL_H = 2.3, 2.6
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#999999",
    "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def load(path):
    S = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        S[(r["graph"], r["version"], r["mode"])][int(r["p"])] = {
            k: float(v) for k, v in r.items() if k not in ("graph", "version", "mode", "p")}
    return S


def p_axis(ax, ps):
    ax.set_xscale("log", base=2)
    ticks = [p for p in [1, 2, 4, 8, 16, 32] if min(ps) <= p <= max(ps)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    for x in (8, 16):
        if min(ps) <= x <= max(ps):
            ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel(T["p"])


def end_labels(ax, ends, log):
    """Ετικέτες στο τέλος των γραμμών (x, y, κείμενο), σπρωγμένες κάθετα ώστε να μην πέφτουν η μία
    πάνω στην άλλη: απόσταση τουλάχιστον 7% του ύψους του άξονα (σε λογαριθμικό άξονα, στον λογάριθμο)."""
    import math
    lo, hi = ax.get_ylim()
    f = (lambda v: math.log10(v)) if log else (lambda v: v)
    g = (lambda v: 10 ** v) if log else (lambda v: v)
    gap = 0.07 * (f(hi) - f(lo))
    ends = sorted(ends, key=lambda e: e[1])
    pos = []
    for x, y, text in ends:
        v = f(y)
        if pos and v < pos[-1] + gap:
            v = pos[-1] + gap
        pos.append(v)
    for (x, y, text), v in zip(ends, pos):
        ax.annotate(text, (x, y), xytext=(x * 1.12, g(v)), textcoords="data", va="center",
                    fontsize=7.5, color="#333333", annotation_clip=False)


def log_ticks(ax):
    """Αριθμοί στον λογαριθμικό άξονα στα 1-2-5 (όχι μόνο στις δυνάμεις του 10)."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def fig_lines(S, graphs, what, outfile):
    fig, axes = plt.subplots(1, len(graphs), figsize=(PANEL_W * len(graphs), PANEL_H), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        allp = set()
        ends = []
        for v in ["openmp", "cilk", "pthreads"]:
            for mode, ls in [("base", "-"), ("opt", "--")]:
                d = S.get((g, v, mode))
                if not d:
                    continue
                ps = sorted(d)
                allp |= set(ps)
                ys = [d[p][what] for p in ps]
                ax.plot(ps, ys, ls, color=COLOR[v], lw=1.4 if mode == "base" else 1.2,
                        marker="o" if mode == "base" else None, ms=2.5, zorder=3)
                if what == "total" and "ci_lo" in d[ps[0]]:
                    # το 95% διάστημα του διαμέσου (scripts/ci.py), λεπτή κάθετη μπάρα σε κάθε p
                    ax.vlines(ps, [d[p]["ci_lo"] for p in ps], [d[p]["ci_hi"] for p in ps],
                              color=COLOR[v], lw=0.8, alpha=0.7, zorder=2)
                if mode == "base":
                    ends.append((ps[-1], ys[-1], NAME[v]))
        if what == "total":
            for sv, ls in [("seq", "-"), ("seq_clang", ":")]:
                d = S.get((g, sv, "base"))
                if d:
                    ax.axhline(d[1]["total"], color=GRAY, lw=0.9, ls=ls, zorder=2)
            ax.set_yscale("log")
            log_ticks(ax)
            ax.set_ylabel(T["total"] if ax is axes[0][0] else "")
        else:
            ps = sorted(allp)
            top = 1.25 * max(S[(g, v, m)][p]["speedup"] for v in COLOR for m in ("base", "opt")
                             if (g, v, m) in S for p in S[(g, v, m)])
            ax.plot(ps, ps, color=GRAY, lw=0.8, ls=":", zorder=1)       # γραμμικό: speedup = p
            ax.set_ylabel(T["speedup"] if ax is axes[0][0] else "")
            ax.set_ylim(0, top)
        p_axis(ax, sorted(allp))
        ax.set_title(g, pad=4)
        end_labels(ax, ends, what == "total")
    handles = [Line2D([], [], color=COLOR[v], lw=1.4, label=NAME[v]) for v in COLOR]
    handles += [Line2D([], [], color="#333333", lw=1.2, ls="-", label=T["base"]),
                Line2D([], [], color="#333333", lw=1.2, ls="--", label=T["opt"])]
    if what == "total":
        handles += [Line2D([], [], color=GRAY, lw=0.9, ls="-", label=T["seq_gcc"]),
                    Line2D([], [], color=GRAY, lw=0.9, ls=":", label=T["seq_clang"])]
    else:
        handles += [Line2D([], [], color=GRAY, lw=0.8, ls=":", label=T["ideal"])]
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


def fig_phases(S, graphs, version, outfile):
    fig, axes = plt.subplots(1, len(graphs), figsize=(PANEL_W * len(graphs), PANEL_H), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        d = S.get((g, version, "base"))
        if not d:
            continue
        ps = sorted(d)
        for ph, c in zip(PHASES, PCOLOR):
            ys = [max(d[p][ph], 1e-3) for p in ps]
            ax.plot(ps, ys, "-", color=c, lw=1.3, marker="o", ms=2.5, zorder=3)
        ax.set_yscale("log")
        log_ticks(ax)
        p_axis(ax, ps)
        ax.set_title(f"{g}, {NAME[version]}", pad=4)
        ax.set_ylabel(T["phases"] if ax is axes[0][0] else "")
    handles = [Line2D([], [], color=c, lw=1.3, marker="o", ms=2.5, label=T[ph])
               for ph, c in zip(PHASES, PCOLOR)]
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


def main():
    S = load(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    os.makedirs(out, exist_ok=True)
    suffix = "" if LANG == "en" else "_el"
    for graphs, tag in [(REAL, ""), (SYNTH, "_synth")]:
        graphs = [g for g in graphs if any(k[0] == g for k in S)]
        if not graphs:
            continue
        fig_lines(S, graphs, "total", f"{out}/total{tag}{suffix}.pdf")
        fig_lines(S, graphs, "speedup", f"{out}/speedup{tag}{suffix}.pdf")
        for v in ["openmp", "cilk", "pthreads"]:
            fig_phases(S, graphs, v, f"{out}/phases_{v}{tag}{suffix}.pdf")
    print(f"wrote figures in {out}/")


if __name__ == "__main__":
    main()
