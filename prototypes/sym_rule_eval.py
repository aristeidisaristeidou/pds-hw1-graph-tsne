"""Πόσο πιο αργός από τον καλύτερο (δυαδική ή μετρητές G) είναι κάθε κανόνας επιλογής,
πάνω στα αποτελέσματα του sym_rule.c (sym_rule_2026-11-25.txt)."""
import re, sys
PP = [1, 2, 4, 6, 8, 12, 16]
G = []
for blk in open(sys.argv[1]).read().split("== ")[1:]:
    title = blk.split(":")[0]
    d = float(re.search(r"mean degree ([\d.]+)", blk).group(1))
    n = int(re.search(r"n (\d+), nnz", blk).group(1))
    row = lambda k: [float(x) for x in re.search(r"^" + k + r"\s+(.*)$", blk, re.M).group(1).split()]
    G.append((title, n, d, row("A binary"), row("G cursors"), row("H compact"), row("R per-row") if "R per-row" in blk else None))
rules = {"πάντα δυαδική": lambda p, d: 0, "πάντα μετρητές": lambda p, d: 1, "ανά γραμμή (R)": "R"}
for t in (4, 6, 8, 12): rules[f"μετρητές αν p <= {t}"] = lambda p, d, t=t: p <= t
for k in (1, 1.5, 2, 2.5, 3): rules[f"μετρητές αν {k}p <= βαθμός"] = lambda p, d, k=k: k * p <= d
print(f"{'κανόνας':30s} {'μέσο':>7s} {'χειρότ.':>8s}   χειρότερη περίπτωση | μόνο p=8,12,16: μέσο, χειρότ.")
for name, f in rules.items():
    L = []
    for title, n, d, A, C, H, R in G:
        for q, p in enumerate(PP):
            best = min(A[q], C[q])
            if f == "R":
                if R is None: continue
                L.append((R[q] / best - 1, title, p)); continue
            L.append(((C[q] if f(p, d) else A[q]) / best - 1, title, p))
    if not L: continue   # 29/11: ο κανόνας R δεν έχει δεδομένα στο sym_rule_2026-11-25.txt (ήταν crash)
    hi = [x[0] for x in L if x[2] >= 8]; w = max(L)
    print(f"{name:30s} {100*sum(x[0] for x in L)/len(L):6.1f}% {100*w[0]:7.0f}%   {w[1][:38]} p={w[2]} | {100*sum(hi)/len(hi):5.1f}%, {100*max(hi):4.0f}%")
print("\nγράφημα, βαθμός: μετρητές ως p (τελευταίο p όπου οι μετρητές δεν είναι πιο αργοί)")
for title, n, d, A, C, H, R in G:
    print(f"  {title[:40]:40s} n={n:8d} d={d:5.1f}  ->", max([p for q, p in enumerate(PP) if C[q] <= A[q]] or [0]))
