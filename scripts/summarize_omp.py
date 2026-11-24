#!/usr/bin/env python3
"""Tables from results/timings/omp_split_<graph>.csv (scripts/sweep_omp.sh).

    python3 scripts/summarize_omp.py [graph ...]

For every graph: the whole run (sum of the phases) for every way of sharing
the work, against the number of threads; then every phase on its own.
Times in ms (medians over whole runs)."""
import csv
import sys
from collections import defaultdict

PHASES = ["P_cond_ms", "P_sym_ms", "attr_ms", "build_ms", "centers_ms", "walk_ms", "grad_ms"]
NAMES = ["P: beta", "P: sym", "attraction", "build", "centers", "walk", "gradient"]


def table(title, rows, ps, fmt="{:8.2f}"):
    print(f"  {title}")
    print("    " + f"{'':22s}" + "".join(f"{'p=' + str(p):>9s}" for p in ps))
    for name, vals in rows:
        cells = "".join(" " + (fmt.format(vals[p]) if p in vals else f"{'-':>8s}") for p in ps)
        print("    " + f"{name:22s}" + cells)


def main():
    graphs = sys.argv[1:] or ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
    for g in graphs:
        try:
            rows = list(csv.DictReader(open(f"results/timings/omp_split_{g}.csv")))
        except FileNotFoundError:
            print(f"{g}: no results yet")
            continue
        ps = sorted({int(r["p"]) for r in rows})
        by = defaultdict(dict)                     # (split, sym) -> p -> row
        for r in rows:
            by[(r["split"], r["sym"])][int(r["p"])] = r
        print(f"== {g}: n = {rows[0]['n']}, nnz = {rows[0]['nnz']}")
        total = [(f"{s} {y}".strip(), {p: sum(float(r[k]) for k in PHASES) for p, r in d.items()})
                 for (s, y), d in by.items()]
        table("whole run", total, ps)
        for k, name in zip(PHASES, NAMES):
            table(name, [(f"{s} {y}".strip(), {p: float(r[k]) for p, r in d.items()})
                         for (s, y), d in by.items()], ps)
        print()


if __name__ == "__main__":
    main()
