#!/usr/bin/env python3
"""Πίνακας συμφωνίας των εκδόσεων (results/outputs/<έκδοση>/, από το scripts/make_outputs.sh).

    python3 scripts/agreement.py [results/outputs] > results/outputs/agreement_<ημ/νία>.txt

Για κάθε γράφημα και έκδοση:
  - ως προς τις τιμές αναφοράς (data/<graph>-ref.mat, μόνο στα δοσμένα γραφήματα): τα σφάλματα της
    εκφώνησης, beta max|x - ref|, Fattr και Frep max|x - ref| / max|ref|, Z |Z - Zref| / Zref·
  - ως προς το seq (gcc) και ως προς το seq_clang: τα ίδια μεγέθη, και αν beta / Fattr είναι ίδια
    bit προς bit ("=").
Οι διαφορές ανάμεσα στις εκδόσεις: beta και F_attr ίδια bit στον ίδιο compiler (εξαίρεση: Cilk /
seq_clang στο F_attr του k49 και του synth1M_w, ≤ 1 ulp από τον compiler, CLAUDE.md «Δεν έγιναν» 2)· F_rep και Z αλλάζουν στο
τελευταίο ψηφίο, γιατί τα αθροίσματα γίνονται με άλλη σειρά (μερικά αθροίσματα ανά thread).
Γράφει και ένα csv (ίδιο όνομα, .csv) δίπλα στο κείμενο αν δοθεί --csv <αρχείο>."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_outputs import errors, load, load_ref  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
csv_path = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
if csv_path in args:
    args.remove(csv_path)
root = args[0] if args else "results/outputs"
versions = [v for v in ["seq", "seq_clang", "openmp", "cilk", "pthreads",
                        "openmp_opt", "cilk_opt", "pthreads_opt"]
            if os.path.isdir(os.path.join(root, v))]
graphs = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP", "synth1M_w", "synth1M_u"]

rows = []
print("Agreement of the versions (scripts/make_outputs.sh, parallel versions with 15 threads;")
print("_opt = -fuse in OpenMP, -fuse -overlap in OpenCilk and Pthreads). Errors as in the assignment:")
print("beta max|x - y|, Fattr and Frep max|x - y| / max|y|, Z |x - y| / y.")
print('"=" : bit for bit identical to the base. Synthetic graphs have no reference values.\n')
for g in graphs:
    have = [v for v in versions if os.path.exists(os.path.join(root, v, g + ".Z.txt"))]
    if not have:
        continue
    print(f"== {g}")
    print(f"{'version':14s} {'against':10s} {'beta':>10s} {'Fattr':>10s} {'Frep':>10s} {'Z':>10s}")
    ref = load_ref(g) if os.path.exists(f"data/{g}-ref.mat") else None
    bases = {b: load(os.path.join(root, b), g) for b in ["seq", "seq_clang"] if b in have}
    for v in have:
        x = load(os.path.join(root, v), g)
        against = []
        if ref is not None:
            against.append(("reference", ref))
        against += [(b, y) for b, y in bases.items() if b != v]
        for name, y in against:
            e = errors(x, y)
            same_b = name != "reference" and (x["beta"] == y["beta"]).all()
            same_f = name != "reference" and (x["Fattr"] == y["Fattr"]).all()
            cells = [("=" if same_b else f"{e[0]:.2e}"), ("=" if same_f else f"{e[1]:.2e}"),
                     f"{e[2]:.2e}", f"{e[3]:.2e}"]
            print(f"{v:14s} {name:10s} " + " ".join(f"{c:>10s}" for c in cells))
            rows.append([g, v, name] + [f"{t:.4e}" for t in e] + [int(same_b), int(same_f)])
    print()

if csv_path:
    with open(csv_path, "w") as f:
        f.write("graph,version,against,beta,Fattr,Frep,Z,beta_bitwise,Fattr_bitwise\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
