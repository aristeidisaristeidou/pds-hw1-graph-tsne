#!/usr/bin/env python3
"""Σύνοψη της μέτρησης ανά thread των Pthreads (make pthreads_prof, σημείο 16).

    python3 scripts/summarize_profile.py "results/profile/2026-11-26/*.txt"

Για κάθε αρχείο (μία εκτέλεση του build/tsne_pthreads_prof με -t) και κάθε φάση, ms ανά
εκτέλεση: ο χρόνος της φάσης (driver, διάμεσος), ο χρόνος μέσα σε δουλειές (pool.c, μέσος
όρος), και πάνω στα threads: δουλειά (min/διάμεσος/max), καθυστέρηση εκκίνησης, αναμονή στο
τέλος των δουλειών, αναμονή στα barriers (διάμεσος/max), και ποιο thread ξεκίνησε πιο αργά."""
import sys, glob, statistics as st, re, os

for f in sorted(glob.glob(sys.argv[1])):
    rows=[l.strip().split(',') for l in open(f) if l.startswith('prof,') and not l.startswith('prof,phase')]
    jobs={l.split(',')[1]:float(l.split(',')[2]) for l in open(f) if l.startswith('prof_jobs')}
    times={}
    for l in open(f):
        m=re.match(r'\s+(P: beta and p_j\|i|P: symmetrize|attraction|tree: build|tree: centers|tree: walk|gradient)\s+([\d.]+)',l)
        if m: times[m.group(1)]=float(m.group(2))
    name=os.path.basename(f)
    print('==',name)
    print('   phase       phase_ms jobs_ms  work(min/med/max)        start(med/max)  endwait(med/max)  barrier(med/max)')
    key={'beta':'P: beta and p_j|i','symmetrize':'P: symmetrize','attraction':'attraction','build':'tree: build','centers':'tree: centers','walk':'tree: walk','gradient':'gradient'}
    for ph in ['beta','symmetrize','attraction','build','centers','walk','gradient']:
        R=[r for r in rows if r[1]==ph]
        if not R: continue
        w=[float(r[3]) for r in R]; b=[float(r[4]) for r in R]; s=[float(r[5]) for r in R]; e=[float(r[6]) for r in R]
        print('   %-11s %7.2f %7.2f  %6.2f/%6.2f/%6.2f   %6.3f/%6.3f   %6.3f/%6.3f   %6.3f/%6.3f   worst start: t%d'%(ph,times.get(key[ph],0),jobs.get(ph,0),min(w),st.median(w),max(w),st.median(s),max(s),st.median(e),max(e),st.median(b),max(b), max(range(len(s)),key=lambda i:s[i])))
