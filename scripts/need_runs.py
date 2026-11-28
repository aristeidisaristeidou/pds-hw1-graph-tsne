#!/usr/bin/env python3
"""Το δεύτερο στάδιο των τελικών μετρήσεων: πόσες εκτελέσεις χρειάζεται κάθε σημείο (scripts/ci.py).

    python3 scripts/need_runs.py <csv του 1ου σταδίου> <στήλες κλειδιού> <στήλη τιμής> [--unit <στήλες>]
            [--per-unit] [--target 0.05] [--cap 30] > need.txt

Για κάθε σημείο (οι στήλες κλειδιού, π.χ. graph,version,mode,p) από τις τιμές του 1ου σταδίου:
πόσες εκτελέσεις συνολικά (scripts/ci.py, runs_needed). Με --unit, ομάδες σημείων που παίρνουν τον
ίδιο αριθμό, το μέγιστο των σημείων τους: (α) όσα συγκρίνονται μεταξύ τους, π.χ. graph,p: όλες οι
εκδόσεις και οι τρόποι στο ίδιο p μετριούνται στους ίδιους γύρους, άρα οι συγκρίσεις στο ίδιο p
μένουν ζευγαρωτές ακόμα κι αν το μηχάνημα αλλάξει μέσα στη νύχτα· (β) όσα τρέχουν σε μία διεργασία
(στο crossover μία διεργασία μετρά όλα τα n μιας έκδοσης και ενός p· εκεί και --per-unit: μία
γραμμή ανά μονάδα). Γράφει «<τιμές του κλειδιού (ή της μονάδας) χωρισμένες με κενό> <πλήθος>», και
στο stderr μια σύνοψη. Τα scripts sweep_*.sh με NEED=need.txt
τρέχουν στον γύρο r μόνο τα σημεία με πλήθος >= r."""
import csv
import sys
from collections import defaultdict

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from ci import runs_needed  # noqa: E402

args = [a for a in sys.argv[1:]]
per_unit = "--per-unit" in args
if per_unit:
    args.remove("--per-unit")
opt = {}
for name in ("--unit", "--target", "--cap"):
    if name in args:
        i = args.index(name)
        opt[name] = args[i + 1]
        del args[i:i + 2]
path, keycols, valcol = args[0], args[1].split(","), args[2]
unitcols = opt["--unit"].split(",") if "--unit" in opt else keycols
target = float(opt.get("--target", 0.05))
cap = int(opt.get("--cap", 30))

V = defaultdict(list)
for r in csv.DictReader(open(path)):
    if not r.get(valcol) or r.get("env_ok", "1") == "0":
        continue
    V[tuple(r[c] for c in keycols)].append(float(r[valcol]))

need = defaultdict(int)
for key, vals in V.items():
    unit = tuple(key[keycols.index(c)] for c in unitcols)
    need[unit] = max(need[unit], runs_needed(vals, target, cap))
unit_of = {key: tuple(key[keycols.index(c)] for c in unitcols) for key in V}
if per_unit:
    for unit, k in sorted(need.items()):
        print(" ".join(unit), k)
else:
    for key in sorted(V):
        print(" ".join(key), need[unit_of[key]])
more = [k for k in need.values() if k > 10]
extra = sum(need[unit_of[key]] - len(V[key]) for key in V)
print(f"{len(V)} points in {len(need)} units; {len(more)} units need more than 10 runs (extra runs "
      f"in all: {extra}; units at the cap {cap}: {sum(k == cap for k in more)})", file=sys.stderr)
