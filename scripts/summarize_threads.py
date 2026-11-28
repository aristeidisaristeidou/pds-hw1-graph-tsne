#!/usr/bin/env python3
"""Σύνοψη των τελικών μετρήσεων (results/timings/threads_<ημ/νία>.csv, scripts/sweep_threads.sh).

    python3 scripts/summarize_threads.py results/timings/threads_2026-11-27.csv [--csv έξοδος.csv]

Για κάθε γράφημα, έκδοση, τρόπο (base / opt) και p, πάνω στις διεργασίες (γύρους):
  - ο διάμεσος του συνόλου (στήλη total: ο συνολικός χρόνος, wall· με -overlap οι φάσεις
    επικαλύπτονται και μόνο αυτός μετρά) και το εύρος (min-max)·
  - πόσες διεργασίες ήταν «κακές»: σύνολο > 1,25 x τον διάμεσο της ίδιας ομάδας (ίδιος ορισμός με
    τις μελέτες των Pthreads, αλλά ως προς την ίδια παραλλαγή: εδώ κάθε ομάδα είναι μία ρύθμιση)·
  - οι διάμεσοι κάθε φάσης·
  - το speedup ως προς το σειριακό του ίδιου compiler και του ίδιου τρόπου (OpenMP, Pthreads ως προς
    seq· Cilk ως προς seq_clang· συμφωνήθηκε 26/11).
Από 28/11 (ο κανόνας των δύο σταδίων, scripts/ci.py) και: το 95% διάστημα εμπιστοσύνης του
διαμέσου (από τις ταξινομημένες τιμές, χωρίς υπόθεση κανονικής κατανομής), το μισό πλάτος του ως %
του διαμέσου, «*» όταν είναι > 5% (ασταθές σημείο), και η μέση τιμή (ο μέσος όρος των μέσων τιμών
μέσα σε κάθε διεργασία, στήλη mean του csv· ό,τι πληρώνει ένας πλήρης t-SNE με ~1000 επαναλήψεις).
Γραμμές με env_ok = 0 (ο έλεγχος περιβάλλοντος απέτυχε για 60 λεπτά) μετρώνται χωριστά και δεν
μπαίνουν στους διαμέσους. Με --csv γράφει και τον πίνακα (για τα γραφήματα, scripts/plot_*.py).
Δουλεύει και για το results/timings/ablation_<ημ>.csv (scripts/sweep_ablation.sh: τρόποι base, fuse,
overlap, opt στα Pthreads ή στο Cilk, και opt_ka<k> στη σάρωση του kA· εκεί το speedup βγαίνει nan,
γιατί δεν υπάρχει σειριακό σε εκείνο το csv)."""
import csv
import math
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci import median_ci  # noqa: E402

PH = ["beta", "sym", "attr", "build", "centers", "walk", "grad"]
path = sys.argv[1]
out_csv = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None

R = defaultdict(list)
skipped = 0
for r in csv.DictReader(open(path)):
    if not r["total"]:
        skipped += 1          # η διεργασία απέτυχε (καμία γραμμή csv)
        continue
    if r.get("env_ok", "1") == "0":
        skipped += 1
        continue
    x = {k: float(r[k]) for k in PH}
    x["total"] = float(r["total"])
    x["mean"] = float(r["mean"]) if r.get("mean") else float("nan")
    R[(r["graph"], r["version"], r["mode"], int(r["p"]))].append(x)

BASE = {"seq": "seq", "openmp": "seq", "pthreads": "seq", "seq_clang": "seq_clang", "cilk": "seq_clang"}
summary = {}
for key, L in R.items():
    tot = [x["total"] for x in L]
    med = st.median(tot)
    lo, hi = median_ci(tot)
    means = [x["mean"] for x in L]
    summary[key] = {
        "n": len(L), "total": med, "min": min(tot), "max": max(tot),
        "bad": sum(t > 1.25 * med for t in tot),
        **{k: st.median(x[k] for x in L) for k in PH},
        "ci_lo": lo, "ci_hi": hi, "hw": (hi - lo) / (2 * med),
        "mean": float("nan") if any(math.isnan(m) for m in means) else st.mean(means),
    }

graphs = [g for g in ["k49_norm_10NN", "com-Amazon", "coPapersDBLP", "synth1M_w", "synth1M_u",
                        "synthR_coPapersDBLP"]
          if any(k[0] == g for k in summary)]
rows = []
if skipped:
    print(f"({skipped} processes left out: failed or env_ok = 0)\n")
MODES = [m for m in ["base", "fuse", "overlap", "opt"] if any(k[2] == m for k in summary)]
# και άλλοι τρόποι (π.χ. opt_ka3 από τη σάρωση του kA, scripts/sweep_ablation.sh με KAS), μετά
MODES += sorted({k[2] for k in summary} - set(MODES), key=lambda m: (m.split("_ka")[0], int(m.split("_ka")[1]) if "_ka" in m else 0))
for g in graphs:
    for mode in MODES:
        print(f"== {g}, {mode} (ms; speedup vs the sequential of the same compiler and mode)")
        print(f"   {'version':10s} {'p':>3s} {'n':>2s} {'median':>9s} {'95% CI':>17s} {'+-%':>5s}  "
              f"{'mean':>8s} {'bad':>3s} {'speedup':>7s}  " + " ".join(f"{k:>8s}" for k in PH))
        for v in ["seq", "seq_clang", "openmp", "cilk", "pthreads"]:
            for p in sorted(k[3] for k in summary if k[:3] == (g, v, mode)):
                s = summary[(g, v, mode, p)]
                b = summary.get((g, BASE[v], mode, 1))
                sp = b["total"] / s["total"] if b else float("nan")
                star = "*" if s["hw"] > 0.05 else " "
                print(f"   {v:10s} {p:3d} {s['n']:2d} {s['total']:9.2f} {s['ci_lo']:8.2f}-{s['ci_hi']:8.2f} "
                      f"{100 * s['hw']:4.1f}{star} {s['mean']:8.2f} {s['bad']:3d} {sp:7.2f}  "
                      + " ".join(f"{s[k]:8.2f}" for k in PH))
                rows.append([g, v, mode, p, s["n"], s["total"], s["min"], s["max"], s["bad"], sp]
                            + [s[k] for k in PH]
                            + [s["ci_lo"], s["ci_hi"], s["hw"], s["mean"], int(s["hw"] > 0.05)])
        print()

if out_csv:
    with open(out_csv, "w") as f:
        f.write("graph,version,mode,p,n,total,min,max,bad,speedup," + ",".join(PH)
                + ",ci_lo,ci_hi,hw,mean,unstable\n")
        for r in rows:
            f.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n")
