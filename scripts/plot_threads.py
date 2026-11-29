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
  speedup.pdf      speedup κάθε έκδοσης ως προς το σειριακό gcc (ίδια βάση για όλες, όπως ο Table 2 του
                   report), σε γραμμικούς άξονες, ώστε να φαίνονται οι διαφορές στα 8-16 threads (σε
                   λογαριθμικό άξονα χρόνου μια διαφορά 10% πιάνει ~3% του ύψους· σχόλιο του χρήστη, 29/11)·
                   ίδιες γραμμές, μπάρες, και το ιδανικό speedup (= p) ως γραμμή-τελεία.
  speedup_nolegend.pdf  το ίδιο χωρίς υπόμνημα: στο report μπαίνει κάτω από το total.pdf, με τα ίδια χρώματα
                   και είδη γραμμών, άρα ένα υπόμνημα αρκεί.
  phases_<έκδ>.pdf οι φάσεις ως προς p, μόνο βασικός τρόπος (οι χρόνοι ανά φάση της εκφώνησης), με τις
                   μπάρες του 95% διαστήματος του διαμέσου κάθε φάσης. Αυτές υπολογίζονται εδώ, από το ωμό
                   αρχείο (threads_<ημ>.csv, δίπλα στη σύνοψη) με το scripts/ci.py, γιατί η σύνοψη έχει
                   διάστημα μόνο για το σύνολο. Είναι φαρδύτερα από του συνόλου: το πλήθος των δειγμάτων
                   διαλέχτηκε για το σύνολο, και οι μικρές φάσεις θορυβούν πιο πολύ (29/11).
  *_synth.pdf      τα ίδια για τα δύο συνθετικά γραφήματα (p = 1, 4, 8, 15, 16).
Ένα πάνελ ανά γράφημα. Οι κάθετες γκρι γραμμές: 8 φυσικοί πυρήνες, 16 λογικοί (SMT).

Χρώματα: οι τρεις πρώτες θέσεις της προεπιλεγμένης κατηγορικής παλέτας του dataviz skill
(μπλε, πορτοκαλί, aqua: ελεγμένες για όλα τα ζεύγη, και για αχρωματοψίες). Το χρώμα ακολουθεί την
έκδοση σε όλα τα γραφήματα. Ετικέτες στο τέλος των γραμμών ΔΕΝ μπαίνουν (απόφαση του χρήστη, 29/11:
έτρωγαν πλάτος από τα πάνελ)· το υπόμνημα είναι σε δύο σειρές: τα εργαλεία, και τι σημαίνει κάθε είδος
γραμμής. Τα νούμερα υπάρχουν σε πίνακα (η σύνοψη, και ο Table 2 του report)."""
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
    "en": {"p": "threads p", "total": "total time (ms)", "speedup": "speedup vs seq gcc",
           "base": "base (phase by phase)", "opt": "optimized",
           "seq_gcc": "seq gcc", "seq_clang": "seq clang", "ideal": "ideal speedup (= p)",
           "ideal_short": "ideal",
           "phases": "time per phase (ms)",
           "beta": "P: β, p(j|i)", "sym": "P: symmetrize", "attr": "attraction",
           "build": "tree: build", "centers": "tree: centers", "walk": "tree: walk",
           "cores": "8 cores", "lcpu": "16 logical"},
    "el": {"p": "threads p", "total": "συνολικός χρόνος (ms)", "speedup": "speedup (seq gcc)",
           "base": "βασικός (φάση-φάση)", "opt": "βελτιστοποιημένος",
           "seq_gcc": "σειρ. gcc", "seq_clang": "σειρ. clang", "ideal": "ιδανικό speedup (= p)",
           "ideal_short": "ιδανικό",
           "phases": "χρόνος ανά φάση (ms)",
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

# Μέγεθος: κάθε πάνελ PANEL_W x PANEL_H ίντσες· τρία πάνελ βγάζουν σχήμα όσο το πλάτος του κειμένου στο
# report (A4, margins 1,0 cm: 190 mm). Τα γραφήματα φτιάχνονται στο τελικό τους μέγεθος και μπαίνουν χωρίς
# σμίκρυνση, ώστε τα γράμματα να μένουν 8-9pt, όσο και το κείμενο (9pt). Ιστορικό: 29/11, 2,3 x 2,3 και
# σμίκρυνση στο 86% (~7pt) -> 2,3 x 2,6 (margins 1,7 cm, 10pt) -> 2,44 x 2,15 (margins 1,3 cm) -> 2,52 x 2,0
# (margins 1,0 cm, υπόμνημα σε μία γραμμή· χώρεμα στις 4 σελίδες, αποφάσεις του χρήστη). Με το υπόμνημα στο
# πάνω 10% του σχήματος, τα πάνελ όλων των σχημάτων (χρόνος, speedup, φάσεις) έχουν το ίδιο ύψος, 1,8 ίντσες.
PANEL_W, PANEL_H = 2.52, 2.0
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


def log_ticks(ax):
    """Αριθμοί στον λογαριθμικό άξονα στα 1-2-5 (όχι μόνο στις δυνάμεις του 10)."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def linear_p_axis(ax, ps):
    """Γραμμικός άξονας των threads (για το speedup): η περιοχή 8-16, όπου διαφέρουν οι εκδόσεις, πιάνει
    περίπου το μισό πλάτος· στα 1-4 όλες είναι πάνω στη γραμμή speedup = p, άρα δεν χάνεται κάτι."""
    top = max(ps)
    ax.set_xticks([t for t in [1, 4, 8, 12, 16, 24, 32] if t <= top])
    ax.set_xlim(0, top + 1)
    for x in (8, 16):
        if x <= top:
            ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel(T["p"])


def fig_lines(S, graphs, what, outfile, legend=True):
    """what = "total": χρόνος, λογαριθμικοί άξονες· "speedup": seq gcc / χρόνος, γραμμικοί άξονες."""
    import numpy as np
    # Χωρίς υπόμνημα το σχήμα παίρνει μόνο το ύψος που έχουν τα πάνελ όταν υπάρχει υπόμνημα (90%): ίδια
    # πάνελ με το total.pdf, και ο χώρος του υπομνήματος κερδίζεται στη σελίδα.
    h = PANEL_H if legend else 0.9 * PANEL_H
    fig, axes = plt.subplots(1, len(graphs), figsize=(PANEL_W * len(graphs), h), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        allp = set()
        seq = S[(g, "seq", "base")][1]["total"]
        val = (lambda t: t) if what == "total" else (lambda t: seq / t)
        for v in ["openmp", "cilk", "pthreads"]:
            for mode, ls in [("base", "-"), ("opt", "--")]:
                d = S.get((g, v, mode))
                if not d:
                    continue
                ps = sorted(d)
                allp |= set(ps)
                ax.plot(ps, [val(d[p]["total"]) for p in ps], ls, color=COLOR[v],
                        lw=1.4 if mode == "base" else 1.2, marker="o" if mode == "base" else None, ms=2.5,
                        zorder=3)
                if "ci_lo" in d[ps[0]]:
                    # το 95% διάστημα του διαμέσου (scripts/ci.py), λεπτή κάθετη μπάρα σε κάθε p· στο speedup
                    # αντιστρέφεται (ο μικρότερος χρόνος δίνει το μεγαλύτερο speedup)
                    ax.vlines(ps, [val(d[p]["ci_lo"]) for p in ps], [val(d[p]["ci_hi"]) for p in ps],
                              color=COLOR[v], lw=0.8, alpha=0.7, zorder=2)
        ps = sorted(allp)
        if what == "total":
            for sv, ls in [("seq", "-"), ("seq_clang", ":")]:
                d = S.get((g, sv, "base"))
                if d:
                    ax.axhline(d[1]["total"], color=GRAY, lw=0.9, ls=ls, zorder=2)
            ax.set_yscale("log")
            log_ticks(ax)
            p_axis(ax, ps)
            ax.set_ylabel(T["total"] if ax is axes[0][0] else "")
        else:
            # Το ιδανικό speedup (= p): γραμμή-τελεία, ώστε να μη μοιάζει με καμία γραμμή του υπομνήματος του
            # χρόνου (εκεί οι κουκίδες είναι το σειριακό clang· σχόλιο του χρήστη, 29/11). Στο πρώτο πάνελ και
            # μια ετικέτα αριστερά της, όπου δεν υπάρχει καμπύλη (εκεί το speedup θα ήταν μεγαλύτερο από p).
            x = np.linspace(1, min(16, max(ps)), 50)
            ax.plot(x, x, color=GRAY, lw=0.8, ls="-.", zorder=1)
            top = 1.15 * max(seq / S[(g, v, m)][p]["total"] for v in COLOR for m in ("base", "opt")
                             if (g, v, m) in S for p in S[(g, v, m)])
            ax.set_ylim(0, top)
            if ax is axes[0][0]:
                y = 0.8 * top
                ax.text(y - 0.6, y, T["ideal_short"], ha="right", va="center", fontsize=7.5, color=GRAY)
            linear_p_axis(ax, ps)
            ax.set_ylabel(T["speedup"] if ax is axes[0][0] else "")
        ax.set_title(g, pad=4)
    if legend:
        h1 = [Line2D([], [], color=COLOR[v], lw=1.4, label=NAME[v]) for v in COLOR]
        h2 = [Line2D([], [], color="#777777", lw=1.4, ls="-", marker="o", ms=2.5, label=T["base"]),
              Line2D([], [], color="#777777", lw=1.2, ls="--", label=T["opt"])]
        if what == "total":
            h2 += [Line2D([], [], color=GRAY, lw=0.9, ls="-", label=T["seq_gcc"]),
                   Line2D([], [], color=GRAY, lw=0.9, ls=":", label=T["seq_clang"])]
        else:
            h2 += [Line2D([], [], color=GRAY, lw=0.8, ls="-.", label=T["ideal"])]
        # Ένα υπόμνημα σε μία γραμμή: τα εργαλεία (χρώματα) και μετά τι σημαίνει κάθε είδος γραμμής.
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(handles=h1 + h2, loc="upper center", ncol=len(h1 + h2), frameon=False,
                   bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.7, handletextpad=0.5)
    else:
        fig.tight_layout()
    fig.savefig(outfile, bbox_inches="tight")
    plt.close(fig)


def load_phase_ci(raw_path):
    """{(γράφημα, έκδοση, τρόπος, p): {φάση: (κάτω, πάνω)}}: το 95% διάστημα του διαμέσου κάθε φάσης, πάνω
    στις διεργασίες του σημείου (οι ίδιες τιμές που δίνουν τους διαμέσους της σύνοψης)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ci import median_ci
    vals = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(raw_path)):
        for ph in PHASES:
            vals[(r["graph"], r["version"], r["mode"], int(r["p"]))][ph].append(float(r[ph]))
    return {k: {ph: median_ci(v) for ph, v in d.items()} for k, d in vals.items()}


def fig_phases(S, graphs, version, outfile, PCI=None):
    fig, axes = plt.subplots(1, len(graphs), figsize=(PANEL_W * len(graphs), PANEL_H), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        d = S.get((g, version, "base"))
        if not d:
            continue
        ps = sorted(d)
        for ph, c in zip(PHASES, PCOLOR):
            ys = [max(d[p][ph], 1e-3) for p in ps]
            ax.plot(ps, ys, "-", color=c, lw=1.3, marker="o", ms=2.5, zorder=3)
            ci = [PCI.get((g, version, "base", p), {}).get(ph) for p in ps] if PCI else []
            if ci and all(ci):
                ax.vlines(ps, [max(lo, 1e-3) for lo, _ in ci], [max(hi, 1e-3) for _, hi in ci],
                          color=c, lw=0.8, alpha=0.7, zorder=2)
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
    raw = sys.argv[1].replace("_summary.csv", ".csv")
    PCI = load_phase_ci(raw) if raw != sys.argv[1] and os.path.exists(raw) else None
    out = sys.argv[2] if len(sys.argv) > 2 else "figures"
    os.makedirs(out, exist_ok=True)
    suffix = "" if LANG == "en" else "_el"
    for graphs, tag in [(REAL, ""), (SYNTH, "_synth")]:
        graphs = [g for g in graphs if any(k[0] == g for k in S)]
        if not graphs:
            continue
        fig_lines(S, graphs, "total", f"{out}/total{tag}{suffix}.pdf")
        fig_lines(S, graphs, "speedup", f"{out}/speedup{tag}{suffix}.pdf")
        fig_lines(S, graphs, "speedup", f"{out}/speedup_nolegend{tag}{suffix}.pdf", legend=False)
        for v in ["openmp", "cilk", "pthreads"]:
            fig_phases(S, graphs, v, f"{out}/phases_{v}{tag}{suffix}.pdf", PCI)
    print(f"wrote figures in {out}/")


if __name__ == "__main__":
    main()
