# Graph t-SNE gradient with Barnes–Hut: sequential, OpenMP, OpenCilk and Pthreads

**Aristeidis Aristeidou** — PDS 2026 (AUTh), Homework 1. The assignment is in [ASSIGNMENT.md](ASSIGNMENT.md);
the report is [report/report.pdf](report/report.pdf).

In the report, every measured number carries a tag such as [E3], and the techniques are written in blue. Both are
web links to this repository on GitHub: [E3] opens the entry E3 of [EXPERIMENTS.md](EXPERIMENTS.md) (the
baseline, data and script behind the number), and a blue term opens its explanation in
[TECHNIQUES.md](TECHNIQUES.md). They open the online files, so they need an internet connection, also when the
PDF is opened from a local copy of the repository. Offline, look up the same entry in the local files: [E3] is
the section "E3" of `EXPERIMENTS.md`.

The program computes one gradient of t-SNE, $4(F^{\mathrm{attr}} - F^{\mathrm{rep}})$, for a large sparse
graph, at a given state $Y_0$. In four phases:

1. $P$: a $\beta_i$ per row by bisection, then the symmetrization;
2. the attraction, a sparse × dense product;
3. the repulsion, with our own adaptive quadtree and a Barnes–Hut walk;
4. the gradient.

There are four versions of the same computation: sequential, OpenMP, OpenCilk and Pthreads. They agree:
- $\beta$ is identical to the last bit;
- $F^{\mathrm{attr}}$ is identical among the versions built with the same compiler, except one unit in the
  last place on two graphs, and within $2\cdot10^{-15}$ between gcc and clang;
- $F^{\mathrm{rep}}$ and $Z$ agree within $4.3\cdot10^{-14}$.

![t-SNE of k49_norm_10NN: the given Y0, and after 500 more iterations with our gradient](figures/embedding_k49_norm_10NN.png)

*Optional part of the assignment: `k49_norm_10NN` colored by its 49 classes. Left: the given $Y_0$. Right:
after 500 more t-SNE iterations with our gradient (`scripts/embed.c`).*

## Results at a glance

AMD Ryzen 9 5900HX (8 cores, 16 hardware threads), WSL2, gcc 13.3 and OpenCilk 3.0, `-O3 -march=native`.
Median total time with 15 threads in optimized mode (ms), and the speedup over the sequential gcc version:

| | `k49_norm_10NN` | `com-Amazon` | `coPapersDBLP` | `synth1M_w` | `synth1M_u` |
|---|---|---|---|---|---|
| sequential (gcc) | 56.1 | 272 | 546 | 2374 | 921 |
| OpenMP   | 8.65 (6.5×) | 38.5 (7.1×) | 92.9 (5.9×) | 409 (5.8×) | 143 (6.4×) |
| OpenCilk | 8.79 (6.4×) | 39.5 (6.9×) | 86.8 (6.3×) | 398 (6.0×) | 141 (6.5×) |
| Pthreads | 6.98 (8.0×) | 38.7 (7.0×) | 84.4 (6.5×) | 366 (6.5×) | 148 (6.2×) |

`synth1M_w` and `synth1M_u` are two synthetic graphs of a million nodes, the robustness test of the report:
weighted, with 20 M nonzeros and no locality, and unweighted (`scripts/make_synthetic.py`).

Errors against the reference results, the same in all versions except $F^{\mathrm{attr}}$ on `com-Amazon`, which
is 4.3e-15 with clang (OpenCilk):

| | `k49_norm_10NN` | `com-Amazon` | `coPapersDBLP` |
|---|---|---|---|
| $\beta$: max abs. error | 1.2e-4 | 0 | 0 |
| $F^{\mathrm{attr}}$: max\|x − ref\| / max\|ref\| | 1.3e-5 | 3.4e-15 | 3.9e-15 |
| $F^{\mathrm{rep}}$: max\|x − ref\| / max\|ref\| | 9.1e-3 | 8.1e-3 | 5.6e-3 |
| $Z$: relative error | 5.0e-3 | 4.8e-3 | 3.6e-3 |

On `k49_norm_10NN`, the exact $O(n^2)$ sum is faster than Barnes–Hut only below $n \approx 1{,}400$–$1{,}800$
points. On all 38,547 points Barnes–Hut is 13× faster sequentially and 15× faster with 15 threads (Pthreads). The
analysis (what limits each phase, 15 or 16 threads, the prediction for `coPapersDBLP`, a bug) is in the
report.

## Repository layout

| Path | What it is |
|---|---|
| `src/common/` | Code shared by all versions: the driver (`main.c`), the declarations (`tsne.h`), the per-row kernels (`kernels.h`), the quadtree geometry, Morton keys and walk of one point (`bh.h`), the bisection for $\beta$ (`bisect.c`), the radix sort (`radix.h`), the checks against the reference (`check.c`), saving the results (`output.c`). |
| `src/seq/` | Sequential version: one file per phase (`pmatrix.c`, `attraction.c`, `tree_adaptive.c`, `walk.c`, `gradient.c`, `direct.c`), plus the fixed-depth tree (`tree_fixed.c`, sequential only). |
| `src/openmp/` | OpenMP version: the same files, and `split.h`, the rule for the chunk sizes. |
| `src/cilk/` | OpenCilk version: the same files, `grain.h` (chunks, `capped_for`), `sum.h` (reducer), `overlap.c` (the two branches at the same time). |
| `src/pthreads/` | Pthreads version: the same files, `pool.c` / `pool.h` (our thread pool with teams, `par_for`), `grain.h`, `overlap.c`. |
| `starter/` | The reader of the `.mat` files, from the course template. |
| `data/` | The three graphs, their $Y_0$ and the reference results (`*.mat`, from the template). Synthetic graphs are generated here and are not in git. |
| `scripts/` | Measurement sweeps (`sweep_*.sh`, `final_runs.sh`), summaries (`summarize_*.py`), plots (`plot_*.py`), checks (`make_outputs.sh`, `check_outputs.py`, `agreement.py`, `compare_stages.py`), small C programs (`crossover.c`, `embed.c`, `calibrate.c`, `pool_bench.c`, `dump_stages.c`, `test_capped.c`), helpers (`envcheck.sh`, `ci.py`, `need_runs.py`, `make_synthetic.py`, `make_renumbered.py`), one-off studies (`compare_layouts.py`, `bgload.py`, `priority_test.sh`), and `report_numbers.py`, which prints, from the files of the repository, every number of the report that no other script prints. Every script starts with a comment that says what it does and how to run it (in Greek, like all the comments in the code). |
| `results/timings/` | Raw timings (`*.csv`, one row per process), logs and summaries. **The main measurement of the report (times, speedups, ablation, crossover) is in the files `*_2026-11-28ci*`.** The older files are earlier studies, kept with the decisions they support; those behind a number of the report are named in its EXPERIMENTS.md entry. |
| `results/outputs/` | The saved $\beta$, $F^{\mathrm{attr}}$, $F^{\mathrm{rep}}$, $Z$ of the sequential version for the three graphs (`seq/`), and the agreement table of all versions (`agreement_2026-11-28ci.txt`). |
| `results/profile/` | Per-thread profiles of the Pthreads version (`make pthreads_prof`). |
| `results/embedding/` | The final $Y$ of the optional picture, for each graph. |
| `figures/` | The figures of the report (`total.pdf`, `speedup_nolegend.pdf`, `phases_*.pdf`, `crossover.pdf`, …; `speedup.pdf` is the same speedup with its own legend), also in Greek (`*_el.pdf`), and the t-SNE pictures (`embedding_*.png`). `mnist-*.png` are the pictures of ASSIGNMENT.md, from the course template. |
| `prototypes/` | Throwaway programs that measured alternatives before a choice, with their printed results (`*.txt`, `*.csv`); copied from outside the repository (one small fix, noted there). Their own `README.md` says what each measured and against which commit it was built. |
| `report/` | The report (`report.tex`, `report.pdf`), and `numbers_inventory.md`, a check of every number of draft 3 of the report against its data file (29/11, in Greek). Its line numbers refer to that draft, and the 21 errors it found are fixed in the final report; the final sources of every number are EXPERIMENTS.md and `scripts/report_numbers.py`. |
| `slides/` | The presentation: `slides.pptx` (PowerPoint, with speaker notes in Greek), `slides.pdf`, and `make_slides.py`, which built the first version from the data files (charts and table of slide 4, crossover chart of slide 5). It needs `python-pptx` (`pip install python-pptx`) and refuses to overwrite `slides.pptx` without `FORCE=1`, since the deck may have been edited by hand after that. `add_backup.py` adds a sixth, hidden slide to the existing deck, for questions only: speedup against the number of threads, base and optimized, on the three graphs. It is not part of the 5-slide talk and is not in `slides.pdf`. |
| `EXPERIMENTS.md` | Every experiment behind a number of the report ([E1]–[E27]): the question, the baseline, the inputs, the result, and the data file and script. |
| `TECHNIQUES.md` | The techniques named in the report (CSR, cursors, Morton order, quads, AVX2, tiling, chunks, work stealing, non-temporal stores, fusion, overlap, …): what each is, how it works, its pros and cons, and where it is in the code. |
| `NOTES.md` | The work journal: bugs, design decisions and the measurements behind them, the prediction for `coPapersDBLP`, and how the AI assistant was used and what it got wrong. |
| `CLAUDE.md` | The working state kept for the AI assistant (in Greek). It also holds some measurements recorded at the time, which EXPERIMENTS.md cites. |

## Requirements

Ubuntu 24.04 (native or WSL2), or a GitHub Codespace from the course template, with:

- gcc (we used 13.3), for the sequential, OpenMP and Pthreads versions;
- OpenCilk 3.0 in `/opt/opencilk-3.0.0`, for the OpenCilk version. Another location works with
  `make CILK_HOME=<path>`;
- matio (`libmatio-dev`), to read the `.mat` files;
- Python 3 with numpy, scipy, matplotlib and h5py, for the scripts and the plots;
- a LaTeX distribution with `latexmk`, only to rebuild the report.

`bash env/setup.sh`, from the template, installs the compilers and matio. The code uses AVX2, so the CPU
must have it (Intel since 2013, AMD since 2015).

## Build

```bash
make                # all four versions: build/tsne_seq, build/tsne_openmp, build/tsne_cilk, build/tsne_pthreads
make seq_clang      # the sequential version built with clang, OpenCilk's compiler
make info           # the compilers and flags of each version
```

All versions use the same flags: `-std=gnu11 -O3 -march=native -ffp-contract=fast -fopenmp-simd`, and
`-ffast-math` only in `bisect.c` (a vectorized `exp`). `make seq_clang` separates the effect of the compiler
from the parallelism: every speedup in the report is over the gcc version. Extra programs:

| Target | Program |
|---|---|
| `make crossover` | `build/crossover_<version>`: exact $O(n^2)$ against Barnes–Hut for the first $n$ points |
| `make embed` | `build/embed_<version>`: the optional picture, t-SNE iterations from $Y_0$ |
| `make calibrate` | `build/calibrate`: memory bandwidth and arithmetic throughput against $p$ |
| `make pthreads_prof` | `build/tsne_pthreads_prof`: Pthreads with times per thread and phase |
| `make pool_bench` | `build/pool_bench`: the cost of an empty parallel job, barrier, create/join |
| `make dump_stages` | `build/dump_stages_<version>`: intermediate results, to find where two versions differ |

## Run

```bash
./build/tsne_seq data/k49_norm_10NN -t 5                          # sequential
OMP_NUM_THREADS=15 GOMP_SPINCOUNT=3000000 ./build/tsne_openmp data/coPapersDBLP -t 5 -fuse
CILK_NWORKERS=15 ./build/tsne_cilk data/com-Amazon -t 5 -fuse -overlap
TSNE_THREADS=15 ./build/tsne_pthreads data/com-Amazon -t 5 -fuse -overlap
```

The program reads `data/<graph>.mat`, `data/<graph>-Y0.mat` and `data/<graph>-ref.mat`. It first checks the
results against the reference (the errors above), then times every phase. Options:

| Option | Meaning |
|---|---|
| `-t R` | a warm-up run, then `R` timed runs; it prints the median and the minimum of each phase |
| `-fuse` | symmetrization and attraction in one pass over $P$, when the rule says it pays (all versions) |
| `-overlap` | Pthreads and OpenCilk only: after $\beta$, the symmetrization and attraction run at the same time as the tree and walk |
| `-direct` | also the exact $O(n^2)$ repulsion, and its time |
| `-o dir` | save $\beta$, $F^{\mathrm{attr}}$, $F^{\mathrm{rep}}$, $Z$ in `dir` |
| `-noref` | no reference file (synthetic graphs) |
| `-theta x`, `-m k`, `-D d` | the opening angle (default 0.5, from the data), the leaf capacity (16) and the maximum depth (16) |
| `-tree fixed -L l` | sequential only: the fixed-depth tree with a $2^l \times 2^l$ grid |

"Optimized mode" in the report is `-fuse` in OpenMP, and `-fuse -overlap` in OpenCilk and Pthreads. The
number of threads is `OMP_NUM_THREADS`, `CILK_NWORKERS` or `TSNE_THREADS`. Without it, every version uses
all hardware threads. The last two lines of the output are machine-readable:

```
csv,<graph>,<n>,<nnz>,<tree>,<L>,<m>,<D>,<quads>,<beta>,<symmetrize>,<attraction>,<build>,<centers>,<walk>,<gradient>,<Frep error>,<Z error>,<fuse>,<overlap>,<total>
csvmean,<mean total>
```

The `csv` line gives the times in ms, as medians over the `R` runs. The `csvmean` line gives the mean
total time.

Environment variables for experiments (without them, the rules described in the report decide):
`TSNE_GRAIN=rule|<rows>`, `TSNE_SYM=cursors|search`, `TSNE_FUSE=always|never`,
`TSNE_SYMBLOCK=always|never`, `TSNE_OVERLAP_A=<k>`, `TSNE_DIRECT_TILE=<points>`. For Pthreads also
`TSNE_WAIT=pbarrier|spin`, `TSNE_SPIN_US`, `TSNE_PIN=1`, and for OpenCilk `TSNE_BLOCKS=<k>`.

## Reproduce

**Correctness: about 3 minutes.**

```bash
scripts/make_outputs.sh                       # results/outputs/<version>/ for every version and graph
python3 scripts/agreement.py --csv results/outputs/agreement.csv > results/outputs/agreement.txt
python3 scripts/check_outputs.py results/outputs/seq          # the saved results against the reference
```

`make_outputs.sh` also runs the two synthetic graphs. Create them first with
`python3 scripts/make_synthetic.py`, or the script skips them.

**All the measurements of the report: about 4 hours on our machine.**

```bash
python3 scripts/make_synthetic.py             # data/synth1M_w, data/synth1M_u (not in git)
python3 scripts/make_renumbered.py coPapersDBLP
D=mine scripts/final_runs.sh                  # writes results/timings/*_mine* and the figures
```

`final_runs.sh` runs four things, using the two-stage rule for the number of samples (see the report and
`scripts/ci.py`):
- the main sweep, all versions in both modes with $p = 1$–$32$;
- the two ablation tables;
- the crossover of the exact sum;
- the agreement table.

It then writes the summaries (`*_summary.txt`, `*_summary.csv`) and the figures. The figures go into
`figures/`, over ours, and the agreement step rewrites `results/outputs/`; `git checkout -- figures results/outputs`
restores ours. Every sweep can be resumed with `START=<round>`.

Measure on a quiet machine. Read the note on `scripts/envcheck.sh` below before you start a sweep.

**About `scripts/envcheck.sh`: it was written for our laptop.** It is a laptop with Windows and WSL2. Before
every graph of every round, the sweeps (`sweep_threads.sh`, `sweep_ablation.sh`, `sweep_crossover.sh`) call
it. Through PowerShell it checks five things:
- the CPU load of Windows is below 15% (`MAXLOAD=<percent>` changes the limit);
- the Windows power mode is "Best performance";
- the laptop is on AC power;
- the WSL2 virtual machine (`vmmemWSL`) runs at High priority, which needs an administrator;
- Windows is not in Modern Standby.

Each check is there because the condition once spoiled our measurements:
- an antivirus scan that started when the laptop was idle took about 4 CPUs;
- a forgotten "Balanced" power mode;
- the laptop went to sleep after the screen turned off.

If a check fails, the sweep waits and checks again every 30 s, for up to an hour per graph (10 minutes in
`sweep_crossover.sh`). After that it measures anyway. The threads and ablation sweeps then write `env_ok=0` in
the CSV; the crossover sweep keeps only the failed checks in its log. What this means on
your machine:
- **On Linux without Windows** the script skips the checks.
- **On another WSL2 machine** the checks run, and unless all five hold, every graph of every round waits for
  an hour. Run the sweeps with `ENVCHECK=0` to skip the checks, and keep the machine quiet yourself.

**Plots and the report.**

```bash
python3 scripts/summarize_threads.py results/timings/threads_2026-11-28ci.csv --csv out.csv > out.txt
python3 scripts/plot_threads.py results/timings/threads_2026-11-28ci_summary.csv figures   # PLOT_LANG=el for Greek
python3 scripts/plot_crossover.py results/timings/crossover_2026-11-28ci.csv figures
cd report && latexmk -pdf report.tex
```

**The picture.**

```bash
make embed
TSNE_THREADS=15 ./build/embed_pthreads data/k49_norm_10NN 500 results/embedding/k49_norm_10NN.bin
python3 scripts/plot_embedding.py k49_norm_10NN results/embedding/k49_norm_10NN.bin figures --iters 500
```

## Saved results

`results/outputs/seq/<graph>.beta.bin` holds $n$ doubles. `<graph>.Fattr.bin` and `<graph>.Frep.bin` hold
$2n$ doubles, $(x_i, y_i)$ for each point in turn, the same layout as $Y_0$ in memory. All are little-endian
IEEE 754, written as they are in memory. `<graph>.Z.txt` holds $Z$ with 17 significant digits. `<graph>.log`
is the program's output, with the errors against the reference.

In Python: `np.fromfile("results/outputs/seq/k49_norm_10NN.Frep.bin").reshape(-1, 2)`.

The other versions give the same results to the precision shown in
`results/outputs/agreement_2026-11-28ci.txt`. `scripts/make_outputs.sh` writes them all.

## How this was made

I designed the program, took every decision and set every rule (grain, fusion, overlap, blocking, the
measurement rule) after seeing measurements, and wrote the prediction for `coPapersDBLP` before measuring it.
I used Claude Code (Anthropic) for several jobs:
- writing the code from designs I approved point by point;
- writing the prototypes and the measurement and plotting scripts, and running the measurements;
- proposing alternatives, with measurements;
- drafting the report, which I revised, and the first version of the slides (`slides/make_slides.py`).

[NOTES.md](NOTES.md) is the full journal. It includes the mistakes of the assistant that I had to catch,
for example a recommendation made without measuring it, hypotheses stated as facts, and rules tuned on part
of the data.

## References (cited in the report)

1. L. van der Maaten. Accelerating t-SNE using tree-based algorithms. *JMLR* 15:3221–3245, 2014.
2. J. Barnes and P. Hut. A hierarchical $O(N \log N)$ force-calculation algorithm. *Nature* 324:446–449, 1986.
3. T. Hoefler and R. Belli. Scientific benchmarking of parallel computing systems. *SC '15*, 2015.
4. S. Beamer, K. Asanović and D. Patterson. Reducing PageRank communication via propagation blocking.
   *IPDPS 2017*, 820–831.
