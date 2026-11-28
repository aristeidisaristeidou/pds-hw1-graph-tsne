#!/usr/bin/env python3
"""Σύνοψη του results/timings/crossover_<ημ/νία>.csv (scripts/sweep_crossover.sh): για κάθε έκδοση και p,
ο διάμεσος των γύρων του λόγου ακριβές / BH ανά n, και το n όπου περνά το 1 (γραμμική παρεμβολή στο
log n: κάτω από αυτό κερδίζει το ακριβές).

    python3 scripts/summarize_crossover.py results/timings/crossover_2026-11-27.csv
"""
import csv,collections,statistics as st,math,sys,os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci import half_width  # noqa: E402  (28/11: το ±% του 95% διαστήματος του διαμέσου, το μέγιστο πάνω στα n)
d=collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(sys.argv[1])):
    d[(r['version'],int(r['p']))][int(r['n'])].append((float(r['bh_ms']),float(r['direct_ms'])))
for k in sorted(d):
    ns=sorted(d[k]); rat=[st.median([x[1]/x[0] for x in d[k][n]]) for n in ns]
    spread=max(max(x[1]/x[0] for x in d[k][n])/min(x[1]/x[0] for x in d[k][n]) for n in ns)
    cross=[]
    for i in range(1,len(ns)):
        if rat[i-1]<1<=rat[i]:
            a,b=math.log(ns[i-1]),math.log(ns[i]); t=(1-rat[i-1])/(rat[i]-rat[i-1]); cross.append(round(math.exp(a+t*(b-a))))
    bh=st.median([x[0] for x in d[k][ns[-1]]]); dr=st.median([x[1] for x in d[k][ns[-1]]])
    hw=max(half_width([x[1]/x[0] for x in d[k][n]]) for n in ns); nr=min(len(d[k][n]) for n in ns)
    print(k,"crossover n ≈",cross," full n: BH %.2f ms, exact %.1f ms, ratio %.1f"%(bh,dr,rat[-1]), " max round spread x%.2f"%spread, " rounds %d, max CI +-%.1f%%"%(nr,100*hw), " ".join(f"{n}:{x:.2f}" for n,x in zip(ns,rat) if n in (500,1000,1250,1500,1750,2000,4000)))
