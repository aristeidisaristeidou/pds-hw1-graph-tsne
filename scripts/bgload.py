#!/usr/bin/env python3
"""Πόση CPU πήραν οι ΑΛΛΕΣ διεργασίες του WSL, και πόσο steal (χρόνος που πήραν τα Windows,
αν το αναφέρει το WSL), όσο έτρεχε μία εντολή:

    TSNE_THREADS=16 python3 scripts/bgload.py ./build/tsne_pthreads data/coPapersDBLP -t 15
"""
import os, subprocess, sys, time
HZ = os.sysconf('SC_CLK_TCK')
def proc_times():
    t = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                f = open(f'/proc/{d}/stat').read()
                name = f[f.index('(')+1:f.rindex(')')]
                v = f[f.rindex(')')+2:].split()
                t[int(d)] = (name, (int(v[11]) + int(v[12])) / HZ)
            except Exception:
                pass
    return t
def cpu_stat():
    v = open('/proc/stat').readline().split()[1:]
    v = list(map(int, v))
    return {'steal': v[7] / HZ, 'total': sum(v[:8]) / HZ}
cmd = sys.argv[1:]
a, s0, w0 = proc_times(), cpu_stat(), time.time()
p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, env=os.environ)
p.wait()
b, s1, w1 = proc_times(), cpu_stat(), time.time()
wall = w1 - w0
others = {}
for pid, (name, tt) in b.items():
    if pid == p.pid or pid == os.getpid(): continue
    d = tt - a.get(pid, (name, 0.0))[1]
    if d > 0: others[name] = others.get(name, 0.0) + d
tot = sum(others.values())
print(f"wall {wall:.2f} s; other WSL processes used {tot:.3f} CPU-s ({100*tot/wall:.1f}% of one CPU); "
      f"steal {s1['steal']-s0['steal']:.3f} CPU-s ({100*(s1['steal']-s0['steal'])/wall:.1f}% of one CPU)")
print("  top:", ", ".join(f"{n} {v:.3f}" for n, v in sorted(others.items(), key=lambda x: -x[1])[:5]))
