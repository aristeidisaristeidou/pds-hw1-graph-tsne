#!/usr/bin/env python3
"""report_numbers.py -- τυπώνει τα νούμερα του report που δεν τα τυπώνει ήδη άλλο script.

    python3 scripts/report_numbers.py            (από τη ρίζα του repository· όλες οι ενότητες)
    python3 scripts/report_numbers.py E3 E8      (μόνο αυτές)

Δεν μετρά τίποτα: διαβάζει μόνο αρχεία που υπάρχουν ήδη στο repository (results/timings, results/outputs,
prototypes, data). Κάθε ενότητα έχει το όνομα της καταχώρισης του EXPERIMENTS.md από την οποία παραπέμπει το
report ([E#]), ώστε όποιος θέλει να ελέγξει ένα νούμερο να ξέρει ποια εντολή το βγάζει.

Γιατί υπάρχει: μερικά νούμερα του κειμένου (π.χ. «8 από τις 5.413 διεργασίες», «34 από 36», τα εύρη ανά
φάση) βγήκαν αρχικά με πρόχειρη Python. Τα δεδομένα ήταν στο repo, ο υπολογισμός όχι. Η απογραφή της 29/11
(report/numbers_inventory.md) έδειξε επίσης ότι νούμερα αντιγραμμένα από στρογγυλεμένους πίνακες έβγαιναν
λάθος· εδώ όλα υπολογίζονται από τις αρχικές τιμές.

Η E8 (ιδιότητες των γραφημάτων) διαβάζει τα .mat με h5py και θέλει ~20 s, κυρίως για το coPapersDBLP.
"""
import collections
import csv
import re
import statistics as st
import sys
import time

T = "results/timings/"
SEL = set(sys.argv[1:])
VERS = ["openmp", "cilk", "pthreads"]                   # οι τρεις παράλληλες εκδόσεις
GIVEN = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]  # τα τρία γραφήματα της εκφώνησης
ALL5 = GIVEN + ["synth1M_w", "synth1M_u"]               # και τα δύο συνθετικά του 1 εκατ.
# Αλληλεπιδράσεις ανά σημείο στο walk: prototypes/walk_stats.c (20/11), καταγεγραμμένες στο NOTES.md
# («Μέτρηση και σύγκριση»). Το πρωτότυπο τυπώνει, δεν γράφει αρχείο· εδώ μόνο για το «ns ανά αλληλεπίδραση».
INTERACTIONS = {"k49_norm_10NN": 460, "com-Amazon": 583, "coPapersDBLP": 591}


def want(sec):
    return not SEL or sec in SEL


def head(sec, title):
    print(f"\n== [{sec}] {title}")


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# Η τελική μέτρηση (E3): η σύνοψη ανά σημείο και οι ωμές διεργασίες.
S = rows(T + "threads_2026-11-28ci_summary.csv")
RAW = rows(T + "threads_2026-11-28ci.csv")


def pt(g, v, m, p):
    """Η γραμμή της σύνοψης για ένα σημείο (γράφημα, έκδοση, τρόπος, p)."""
    for r in S:
        if r["graph"] == g and r["version"] == v and r["mode"] == m and int(r["p"]) == p:
            return r
    raise KeyError((g, v, m, p))


def x(r, k):
    return float(r[k])


if want("E1"):
    head("E1", "μηχάνημα: εύρος ζώνης ανάγνωσης και αριθμητική (calibrate_2026-11-27.txt)")
    read = {}
    for line in open(T + "calibrate_2026-11-27.txt"):
        m = re.match(r"\s*(\d+)\s*\|\s*([\d.]+)\s*\|.*\(([\d.]+)\)", line)
        if m:
            read[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    for p, (bw, ar) in sorted(read.items()):
        print(f"  p={p:2d}: ανάγνωση {bw:5.1f} GB/s ({bw / read[1][0]:.2f}x του 1)   αριθμητική x{ar:.2f}")

if want("E2"):
    head("E2", "γιατί πολλές διεργασίες: k49, 16 threads, άθροισμα των διαμέσων των φάσεων ανά διεργασία "
               "(priority_2026-11-27_8r.csv, 9 εκτελέσεις ανά διεργασία)")
    ph = ["beta", "sym", "attr", "build", "centers", "walk", "grad"]
    tot = sorted(sum(x(r, k) for k in ph) for r in rows(T + "priority_2026-11-27_8r.csv")
                 if r["graph"] == "k49_norm_10NN" and r["p"] == "16")
    fast = [t for t in tot if t < 10.5]
    slow = [t for t in tot if 10.5 <= t < 15]
    other = [t for t in tot if t >= 15]
    print(f"  {len(tot)} διεργασίες: {len(fast)} στα {min(fast):.1f}-{max(fast):.1f} ms, "
          f"{len(slow)} στα {min(slow):.1f}-{max(slow):.1f} ms, άλλες: {[round(t, 1) for t in other]}")

if want("E3"):
    head("E3", "τελική μέτρηση (threads_2026-11-28ci*): Table 2, εύρη, σταθερότητα, 15 ή 16")
    PH = ["beta", "sym", "attr", "build", "centers", "walk", "total"]
    print("  Table 2: seq gcc / Pthreads base p=15 / speedup, ms")
    for g in GIVEN + ["synth1M_w"]:
        s, t = pt(g, "seq", "base", 1), pt(g, "pthreads", "base", 15)
        print(f"   {g:14s}", "  ".join(f"{k} {x(s, k):.4g}/{x(t, k):.4g}/{x(s, k) / x(t, k):.2f}" for k in PH))
    print("  Table 2, optimized p=15: σύνολο ms (speedup ως προς seq gcc base)")
    for g in ALL5:
        s = x(pt(g, "seq", "base", 1), "total")
        print(f"   {g:14s}", "  ".join(f"{v} {x(pt(g, v, 'opt', 15), 'total'):.4g} "
                                       f"({s / x(pt(g, v, 'opt', 15), 'total'):.2f})" for v in VERS))

    # Εύρη ανά φάση: base, p=15, οι τρεις εκδόσεις, speedup ως προς seq gcc.
    def rng(phase, graphs):
        sp = [x(pt(g, "seq", "base", 1), phase) / x(pt(g, v, "base", 15), phase) for g in graphs for v in VERS]
        return f"{min(sp):.2f}-{max(sp):.2f}"
    print("  εύρη speedup ανά φάση (base, p=15, 3 εκδόσεις, ως προς seq gcc):")
    groups = [("walk", ALL5), ("beta", ["k49_norm_10NN", "synth1M_w"]),
              ("beta", ["com-Amazon", "coPapersDBLP", "synth1M_u"]), ("attr", ALL5),
              ("sym", ["k49_norm_10NN"]), ("sym", ["synth1M_w"]), ("sym", ["com-Amazon", "coPapersDBLP"]),
              ("sym", ["synth1M_u"]), ("build", ALL5), ("centers", ALL5), ("total", ALL5)]
    for phase, gs in groups:
        print(f"   {phase:8s} {rng(phase, gs):10s} {', '.join(gs)}")

    n_unst = sum(int(r["unstable"]) for r in S)
    ns = [int(r["n"]) for r in S]
    print(f"  σημεία {len(S)}: με 95% CI <= +-5% {len(S) - n_unst}, ασταθή {n_unst}; δείγματα ανά σημείο "
          f"{min(ns)}-{max(ns)}")

    # Διεργασίες πάνω από το διπλάσιο του διαμέσου του σημείου τους.
    byp = collections.defaultdict(list)
    for r in RAW:
        byp[(r["graph"], r["version"], r["mode"], int(r["p"]))].append(r)
    big = []
    for k, rs in byp.items():
        med = st.median(x(r, "total") for r in rs)
        big += [(k, x(r, "total"), med, int(r["time"])) for r in rs if x(r, "total") > 2 * med]
    print(f"  διεργασίες {len(RAW)}: > 2x του διαμέσου του σημείου τους {len(big)}, "
          f"από αυτές στα 16 threads {sum(1 for b in big if b[0][3] == 16)}")
    for k, tt, med, ts in sorted(big, key=lambda b: b[3]):
        print(f"   {time.strftime('%H:%M:%S', time.localtime(ts))}  {k[0]} {k[1]} {k[2]} p={k[3]}: "
              f"{tt:.1f} ms (διάμεσος {med:.1f})")

    # 15 threads έναντι του καλύτερου p, για κάθε (γράφημα, έκδοση, τρόπο). Δύο κριτήρια· το report
    # χρησιμοποιεί το (α).
    a = b = n = 0
    out = []
    for g in sorted({r["graph"] for r in S}):
        for v in VERS:
            for m in ["base", "opt"]:
                pts = [r for r in S if r["graph"] == g and r["version"] == v and r["mode"] == m]
                best, r15 = min(pts, key=lambda r: x(r, "total")), pt(g, v, m, 15)
                n += 1
                ia = x(r15, "ci_lo") <= x(best, "total")     # (α) ο διάμεσος του καλύτερου στο CI των 15
                ib = x(r15, "total") <= x(best, "ci_hi")     # (β) ο διάμεσος των 15 στο CI του καλύτερου
                a += ia
                b += ib
                if not (ia and ib):
                    out.append(f"   {g} {v} {m}: καλύτερο p={best['p']}, τα 15 πιο αργά κατά "
                               f"{100 * (x(r15, 'total') / x(best, 'total') - 1):.2f}%  (α) {ia} (β) {ib}")
    print(f"  15 threads: (α) ο διάμεσος του καλύτερου p μέσα στο 95% CI των 15: {a} από {n}; "
          f"(β) ο διάμεσος των 15 μέσα στο CI του καλύτερου: {b} από {n}")
    print("\n".join(out))

    # Υποσημείωση: διάμεσος, μέση τιμή (μέσος των μέσων ανά διεργασία) και η μέση χωρίς τις διεργασίες > 2x.
    for g, v, m in [("coPapersDBLP", "openmp", "opt"), ("k49_norm_10NN", "pthreads", "opt")]:
        for p in (15, 16):
            rs = byp[(g, v, m, p)]
            med = st.median(x(r, "total") for r in rs)
            keep = [x(r, "mean") for r in rs if x(r, "total") <= 2 * med]
            print(f"  υποσημείωση {g} {v} {m} p={p}: {len(rs)} διεργασίες, διάμεσος {med:.2f}, μέση "
                  f"{st.mean(x(r, 'mean') for r in rs):.2f}, χωρίς τις > 2x {st.mean(keep):.2f} "
                  f"({len(rs) - len(keep)} έξω)")

    # Κόστος ανά μονάδα δουλειάς, σειριακά (seq gcc base).
    nnz = {"k49_norm_10NN": 618158, "com-Amazon": 1851744, "coPapersDBLP": 30491458}   # E8
    npts = {"k49_norm_10NN": 38547, "com-Amazon": 334863, "coPapersDBLP": 540486}      # E8
    for g in GIVEN:
        s = pt(g, "seq", "base", 1)
        print(f"  {g:14s} έλξη {1e6 * x(s, 'attr') / nnz[g]:.2f} ns ανά μη μηδενικό; walk "
              f"{1e6 * x(s, 'walk') / (npts[g] * INTERACTIONS[g]):.2f} ns ανά αλληλεπίδραση")
    t = pt("coPapersDBLP", "pthreads", "base", 15)
    s = pt("coPapersDBLP", "seq", "base", 1)
    mem = ["beta", "sym", "attr"]
    print(f"  coPapersDBLP, μερίδιο των beta + sym + attr στο σύνολο: Pthreads p=15 "
          f"{100 * sum(x(t, k) for k in mem) / x(t, 'total'):.1f}% (με την κατασκευή "
          f"{100 * sum(x(t, k) for k in mem + ['build']) / x(t, 'total'):.1f}%), σειριακά "
          f"{100 * sum(x(s, k) for k in mem) / x(s, 'total'):.1f}%")
        # OpenMP: ο optimized είναι μόνο fusion· ίδια μέθοδος με το E4 (διάμεσος του λόγου opt / base ανά γύρο).
    for g in ALL5:
        b = {r["round"]: x(r, "total") for r in byp[(g, "openmp", "base", 15)]}
        o = {r["round"]: x(r, "total") for r in byp[(g, "openmp", "opt", 15)]}
        q = [o[k] / b[k] for k in b if k in o]
        print(f"  OpenMP p=15 {g:14s}: opt / base ανά γύρο, διάμεσος {st.median(q):.3f} "
              f"({100 * (1 - st.median(q)):+.1f}% ταχύτερο), ταχύτερο σε {sum(1 for y in q if y < 1)} / {len(q)}")
    a1, b1 = pt("coPapersDBLP", "seq", "base", 1), pt("synthR_coPapersDBLP", "seq", "base", 1)
    print(f"  αναρίθμηση (synthR_coPapersDBLP / coPapersDBLP): σειριακή έλξη {x(b1, 'attr') / x(a1, 'attr'):.3f}x")
    for v in VERS:
        print(f"   {v:8s} σύνολο p=15: base {x(pt('synthR_coPapersDBLP', v, 'base', 15), 'total') / x(pt('coPapersDBLP', v, 'base', 15), 'total'):.3f}x"
              f", opt {x(pt('synthR_coPapersDBLP', v, 'opt', 15), 'total') / x(pt('coPapersDBLP', v, 'opt', 15), 'total'):.3f}x")
        # Οι μπάρες του Fig. 1: πόσες φαίνονται (μισό-πλάτος > 4%), και τα διαστήματα των φάσεων (κάτω σειρά)
    par = [r for r in S if r["graph"] in GIVEN and r["version"] in VERS]
    vis = [r for r in par if x(r, "hw") > 0.04]
    print(f"  Fig. 1: σημεία των παράλληλων εκδόσεων στα 3 γραφήματα {len(par)}, μισό-πλάτος > 4% {len(vis)}, "
          f"από αυτά ασταθή {sum(int(r['unstable']) for r in vis)} (όλα τα ασταθή αυτών των γραφημάτων: "
          f"{sum(int(r['unstable']) for r in S if r['graph'] in GIVEN)})")
    sys.path.insert(0, "scripts")
    from ci import median_ci
    for ph in ["walk", "sym", "beta", "centers", "attr", "build"]:
        hws = []
        for g in GIVEN:
            for p in sorted({k[3] for k in byp if k[0] == g and k[1] == "pthreads" and k[2] == "base"}):
                v = [x(r, ph) for r in byp[(g, "pthreads", "base", p)]]
                lo, hi = median_ci(v); m = st.median(v)
                hws.append(max(m - lo, hi - m) / m)
        print(f"  φάσεις, Pthreads base, {ph:8s}: μισό-πλάτος διάμεσος {100 * st.median(hws):4.1f}%, "
              f"μέγιστο {100 * max(hws):4.1f}%, > 5%: {sum(1 for y in hws if y > 0.05)}/{len(hws)}")
    log = [l.split()[0] for l in open(T + "final_2026-11-28ci.log") if re.match(r"\d\d:\d\d:\d\d ", l)]
    print(f"  η συνεδρία: {log[0]} - {log[-1]} (final_2026-11-28ci.log)")

if want("E4"):
    head("E4", "optimized έναντι base στους ίδιους γύρους (ablation_2026-11-28ci_*.csv): "
               "διάμεσος του λόγου opt / base ανά γύρο")
    for tool in ["pthreads", "cilk"]:
        d = collections.defaultdict(lambda: collections.defaultdict(dict))
        for r in rows(T + f"ablation_2026-11-28ci_{tool}.csv"):
            d[(r["graph"], int(r["p"]))][r["mode"]][r["round"]] = x(r, "total")
        for (g, p), m in sorted(d.items()):
            ks = [k for k in m["base"] if k in m["opt"]]
            q = [m["opt"][k] / m["base"][k] for k in ks]
            print(f"  {tool:8s} {g:14s} p={p:2d}: opt {100 * (1 - st.median(q)):+6.1f}% ταχύτερο, "
                  f"ταχύτερο σε {sum(1 for y in q if y < 1)} / {len(q)} γύρους")

if want("E5"):
    head("E5", "ακριβές O(n^2) έναντι Barnes-Hut (crossover_2026-11-28ci.txt, από scripts/summarize_crossover.py)")
    for line in open(T + "crossover_2026-11-28ci.txt"):
        m = re.match(r"\('(\w+)', (\d+)\) crossover n ≈ \[(\d+)\]\s+full n: BH ([\d.]+) ms, exact ([\d.]+) ms, "
                     r"ratio ([\d.]+)", line)
        if m:
            print(f"  {m.group(1):8s} p={m.group(2):2s}: το ακριβές κερδίζει κάτω από n ≈ {m.group(3)}; "
                  f"σε όλο το k49 BH {m.group(4)} ms, ακριβές {m.group(5)} ms ({m.group(6)}x)")

if want("E6"):
    head("E6", "ορθότητα και συμφωνία (results/outputs/agreement_2026-11-28ci.txt)")
    g = None
    ref = collections.defaultdict(set)
    mx = collections.defaultdict(float)
    cilk_clang = []
    for line in open("results/outputs/agreement_2026-11-28ci.txt"):
        if line.startswith("== "):
            g = line[3:].strip()
            continue
        f = line.split()
        if len(f) != 6 or f[0] == "version":
            continue
        val = [0.0 if s == "=" else float(s) for s in f[2:]]
        if f[1] == "reference":
            ref[g].add(tuple(f[2:]))           # τα σφάλματα ως προς την αναφορά, ανά έκδοση
            continue
        gcc = {"seq", "openmp", "pthreads", "openmp_opt", "pthreads_opt"}
        same_cc = (f[0] in gcc) == (f[1] == "seq")
        key = "Fattr ίδιος compiler" if same_cc else "Fattr gcc έναντι clang"
        mx[key] = max(mx[key], val[1])
        mx["Frep"] = max(mx["Frep"], val[2])
        mx["Z"] = max(mx["Z"], val[3])
        if same_cc and val[1] > 0:
            cilk_clang.append(f"{g}: {f[0]} έναντι {f[1]} {f[3]}")
    for g, s in ref.items():
        print(f"  {g}: σφάλματα ως προς την αναφορά (beta, Fattr, Frep, Z): {sorted(s)}")
    print("  μέγιστες διαφορές μεταξύ εκδόσεων: " + ", ".join(f"{k} {v:.3g}" for k, v in mx.items()))
    print("  Fattr όχι ίδια bit με τον ίδιο compiler: " + "; ".join(cilk_clang))

if want("E8"):
    head("E8", "ιδιότητες των γραφημάτων, από τα data/*.mat")
    import h5py
    import numpy as np
    u = 10                                                   # η perplexity της εκφώνησης
    for g in GIVEN:
        A = h5py.File(f"data/{g}.mat", "r")["A"]             # CSC του MATLAB· ο W είναι συμμετρικός
        jc = A["jc"][()].astype(np.int64)
        ir = A["ir"][()].astype(np.int64)
        w = A["data"][()]
        n, nz = len(jc) - 1, len(ir)
        d = np.diff(jc)
        row = np.repeat(np.arange(n), d)
        has = np.flatnonzero(d > 0)
        equal = np.zeros(n, bool)                            # όλα τα βάρη της γραμμής ίσα
        equal[has] = np.maximum.reduceat(w, jc[has]) == np.minimum.reduceat(w, jc[has])
        unif = (d <= u) | equal                              # ομοιόμορφη γραμμή (εκφώνηση)
        Y = h5py.File(f"data/{g}-Y0.mat", "r")["Y0"][()]
        _, inv, cnt = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
        ident = (cnt[inv.ravel()] > 1).mean()                # σημεία που μοιράζονται θέση με άλλο
        big = d > u
        print(f"  {g}: n {n}, μη μηδενικά {nz} (= 2 x ακμές), βαθμός {d.min()} / {int(np.median(d))} / "
              f"{d.max()}; ομοιόμορφες γραμμές {100 * unif.mean():.1f}%"
              + (f", μέσος βαθμός των άλλων {d[~unif].mean():.1f}" if (~unif).any() else "")
              + f"; στις γραμμές με d > u {100 * d[big].sum() / nz:.1f}% των μη μηδενικών = "
              f"{8e-6 * d[big].sum():.1f} MB βαρών (όλα {8e-6 * nz:.1f} MB); διάμεσος |i - j| "
              f"{np.median(np.abs(ir - row)):.1f}; ταυτόσημα σημεία {100 * ident:.1f}%")

if want("E10"):
    head("E10", "δέντρα, σειριακό walk με quads (trees_quads_seq_*.csv, 19/11) και coPapersDBLP "
                "(prediction_coPapersDBLP.csv, 20/11)")
    for g in ["k49_norm_10NN", "com-Amazon"]:
        rs = rows(T + f"trees_quads_seq_{g}.csv")
        ad = {r["m"]: x(r, "walk_ms") for r in rs if r["tree"] == "adaptive"}
        bf = min((r for r in rs if r["tree"] == "fixed"), key=lambda r: x(r, "walk_ms"))
        ba = min((r for r in rs if r["tree"] == "adaptive"), key=lambda r: x(r, "walk_ms"))
        print(f"  {g}: adaptive walk ανά m {', '.join(f'{m} {t:.1f}' for m, t in ad.items())} ms; "
              f"καλύτερο fixed {x(bf, 'walk_ms'):.1f} (L={bf['L']}, m={bf['m']}), "
              f"καλύτερο adaptive {x(ba, 'walk_ms'):.1f} (m={ba['m']})")
    r = {q["phase"]: q for q in csv.DictReader(l for l in open(T + "prediction_coPapersDBLP.csv")
                                               if not l.startswith("#"))}
    print(f"  coPapersDBLP: walk adaptive {r['walk']['adaptive_median']} / fixed {r['walk']['fixed_median']} ms, "
          f"κατασκευή {r['tree_build']['adaptive_median']} / {r['tree_build']['fixed_median']} ms")

if want("E13"):
    head("E13", "κανόνας grain έναντι σταθερού κομματιού 64, φάσεις γραμμών "
                "(prototypes/grain_rule_2026-11-26.txt; '+' / '-' = πέρα από τον θόρυβο, min-max)")
    cur, g, d = None, None, collections.defaultdict(dict)
    for line in open("prototypes/grain_rule_2026-11-26.txt"):
        m = re.match(r"### (\w+) p=(\d+)", line)
        if m:
            cur = (m.group(1), int(m.group(2)))
        m = re.match(r"== (.*?):", line)
        if m:
            g = m.group(1)
        m = re.match(r"\s+TSNE_GRAIN=(\S+)\s+γραμμές\s+([\d.]+)\s+\[([\d.]+)-([\d.]+)\]", line)
        if m:
            d[(cur, g)][m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
    for tool in ["OpenMP", "Cilk"]:
        res = []
        for (c, g), v in sorted(d.items()):
            if c[0] != tool:
                continue
            (r, rlo, rhi), (f, flo, fhi) = v["rule"], v["64"]
            mark = "+" if rhi < flo else "-" if rlo > fhi else "."
            res.append((r / f - 1, mark))
            print(f"  {tool:6s} p={c[1]:2d} {g[:34]:34s} κανόνας {r:7.2f}, 64 {f:7.2f} ms: {100 * (r / f - 1):+5.1f}% {mark}")
        print(f"  {tool}: {len(res)} περιπτώσεις, ταχύτερος πέρα από τον θόρυβο "
              f"{sum(1 for q in res if q[1] == '+')}, πιο αργός πέρα από τον θόρυβο {sum(1 for q in res if q[1] == '-')}, "
              f"ταχύτερος κατά >= 9.5%: {sum(1 for q in res if q[0] <= -0.095)}")

if want("E14"):
    head("E14", "μοίρασμα του walk στο OpenMP, coPapersDBLP (omp_split_4a01095_coPapersDBLP.csv, κώδικας της 24/11)")
    for r in rows(T + "omp_split_4a01095_coPapersDBLP.csv"):
        if r["p"] in ("8", "16"):
            print(f"  p={r['p']:2s} {r['split']:12s} walk {x(r, 'walk_ms'):6.1f} ms")

if want("E17"):
    head("E17", "παράλληλο prefix του radix, κατασκευή (radix_prefix_ab_2026-11-27.csv, διάμεσος 5 γύρων)")
    d = collections.defaultdict(list)
    for r in rows(T + "radix_prefix_ab_2026-11-27.csv"):
        d[(r["graph"], r["version"], int(r["p"]), r["which"])].append(x(r, "build"))
    for (g, v, p, w), b in sorted(d.items()):
        if w == "old" and p >= 15:
            o, nw = st.median(b), st.median(d[(g, v, p, "new")])
            print(f"  {g:14s} {v:8s} p={p}: σειριακό prefix {o:.3f} -> παράλληλο {nw:.3f} ms ({100 * (nw / o - 1):+.0f}%)")

if want("E18"):
    head("E18", "δεξαμενή Pthreads: create + join ανά παράλληλη δουλειά (pool_bench_2026-11-27.csv, 3 εκτελέσεις)")
    cj = collections.defaultdict(list)
    for r in rows(T + "pool_bench_2026-11-27.csv"):
        if r["wait"] == "spin" and r["spin_us"] == "default":
                        cj[int(r["p"])].append((x(r, "create_join_us"), x(r, "team_run_us")))
        if r["p"] in ("15", "16"):
            print(f"  p={r['p']} αναμονή {r['wait']:8s} spin {r['spin_us']:7s}: barrier {x(r, 'barrier_us'):8.2f} us")
    for p, v in sorted(cj.items()):
        print(f"  p={p:2d}: create + join {min(a for a, _ in v):.0f}-{max(a for a, _ in v):.0f} us; "
              f"άδεια δουλειά στη δεξαμενή {min(b for _, b in v):.2f}-{max(b for _, b in v):.2f} us")
