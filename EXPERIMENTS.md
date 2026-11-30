# Experiments behind the numbers of the report

Every measured number in `report/report.pdf` carries a tag [E#] that points to one entry below. Each entry says
what was asked, what was compared with what (the baseline), on which inputs and thread counts, what came out,
and where the data and the script are. Techniques named here are explained in [`TECHNIQUES.md`](TECHNIQUES.md).

Conventions:
- Times are medians in ms unless stated otherwise; $p$ is the number of threads (workers in OpenCilk).
- "Sequential" is the sequential version built with gcc; "base" and "optimized" are the two modes of the
  parallel versions (report, Section 3).
- Commands run from the root of the repository. `python3 scripts/report_numbers.py E3` prints the numbers of
  entry E3 that no other script prints (it only reads files; no new timing).
- **Recorded at the time** means that the raw output was not saved to a file: the numbers were written into
  `NOTES.md` or `CLAUDE.md` on that day, and the commit is given so that the record can be read in the git
  history (e.g. `git show ada358c:CLAUDE.md`). They were not measured again (a decision of the author on
  2026-11-29).
- Before 2026-11-26 the Windows power mode was not checked before each measurement, and on 2026-11-25/26 it was
  found on "Balanced". Comparisons made inside one run (alternatives in the same rounds) stay valid; absolute
  times of those days are a little slower than the final ones.
- All measurements ran on the laptop of [E1].

| | Experiment | Date | Report |
|---|---|---|---|
| [E1](#e1) | Machine and calibration | 27/11 | §1, §5 |
| [E2](#e2) | Why many processes | 27/11 | §1 |
| [E3](#e3) | The final measurement | 28/11 | §1, §5, Table 2, Fig. 1 |
| [E4](#e4) | What the optimized mode gives | 28/11 | §5 |
| [E5](#e5) | Exact sum against Barnes–Hut | 28/11 | §6, Fig. 2 |
| [E6](#e6) | Correctness and agreement | 28/11 | §4, Table 1 |
| [E7](#e7) | Prediction for `coPapersDBLP` | 20/11 | §6, Table 3 |
| [E8](#e8) | Properties of the graphs | — | §2, §5, §6 |
| [E9](#e9) | Interactions per point | 20/11 | §2, §5, §6 |
| [E10](#e10) | Trees: Morton order, quads, leaf size, fixed or adaptive | 17–20/11 | §2 |
| [E11](#e11) | A crowded blob of points | 20/11 | §2 |
| [E12](#e12) | Rule for the parallel symmetrization | 25–26/11 | §2 |
| [E13](#e13) | Rule for the chunk size | 26/11 | §3 |
| [E14](#e14) | Static or dynamic split | 24/11 | §3 |
| [E15](#e15) | Per-thread profile | 26/11 | §3 |
| [E16](#e16) | Non-temporal stores | 24/11 | §3 |
| [E17](#e17) | Parallel prefix sum of the radix sort | 27/11 | §3 |
| [E18](#e18) | Thread pool and waiting | 27/11 | §3 |
| [E19](#e19) | Rule for fusion | 27/11 | §3 |
| [E20](#e20) | Overlap | 26–27/11 | §3 |
| [E21](#e21) | Propagation blocking | 27–28/11 | §5 |
| [E22](#e22) | Tiling of the exact sum | 27/11 | §2, §6 |
| [E23](#e23) | The bug: a slow symmetrization | 17/11 | §6 |
| [E24](#e24) | A function call per row | 17/11 | §2 |
| [E25](#e25) | The run that comes before | 28/11 | §1 |
| [E26](#e26) | 200 iterations in one process | 28/11 | §5 |
| [E27](#e27) | Antivirus and sleep | 27/11 | §1 |

---

<a id="e1"></a>
## E1. Machine and calibration

- **Machine:** AMD Ryzen 9 5900HX, 8 cores, 2 hardware threads each; L1d 32 KB and L2 512 KB per core, L3 16 MB
  shared (`lscpu`, `getconf`); 15.4 GiB of RAM, 10 GB given to WSL2 (`.wslconfig`), Ubuntu 24.04. gcc 13.3,
  OpenCilk 3.0 (clang 19.1.7); flags in `make info`.
- **Question:** how do memory bandwidth and arithmetic throughput grow with $p$ on this machine?
- **How:** `make calibrate` (`scripts/calibrate.c`), 2026-11-27 11:06, power mode checked; array of 512 MB,
  median of 9.
- **Result:** read bandwidth 11.7 / 22.7 / **37.7** / 29.5 / 24.3 GB/s at $p$ = 1 / 2 / 4 / 8 / 16 (3.2× at 4,
  then it falls); normal writes 8–10 GB/s at every $p$; non-temporal writes 20–31 GB/s; arithmetic 1.97 / 3.83 /
  5.18 / **8.40**× at 2 / 4 / 8 / 16.
- **Data:** `results/timings/calibrate_2026-11-27.txt`; `python3 scripts/report_numbers.py E1`.

<a id="e2"></a>
## E2. Why many processes

- **Question:** does a higher priority inside WSL or pinning help at 15–16 threads, and is the noise per run or
  per process?
- **How:** `scripts/priority_test.sh`, 2026-11-27, 8 rounds; `k49_norm_10NN` and `coPapersDBLP` at 15 and 16
  threads; OpenMP and Pthreads with `nice` 0 and −10, Pthreads with pinning; each process `-t 9` (a warm-up and
  9 timed runs, median of each phase).
- **Result:** no stable gain from priority or pinning. At 16 threads on `k49_norm_10NN`, the 40 processes took
  (sum of the phase medians) either **8.4–9.9 ms (18 processes) or 11.2–14.0 ms (21)**, and one 20.3 ms: a
  process is fast or slow in most of its runs. Hence many processes, not more runs in one.
- **Data:** `results/timings/priority_2026-11-27_8r.csv`; `python3 scripts/report_numbers.py E2`.

<a id="e3"></a>
## E3. The final measurement

- **Question:** the time of each phase and the total, for every version, mode and $p$.
- **How:** `scripts/final_runs.sh` (calls `scripts/sweep_threads.sh`), 2026-11-28, 03:06:51–07:12:59, one
  session, code frozen.
  - Versions: sequential gcc and clang, OpenMP, OpenCilk, Pthreads; base and optimized mode (`-fuse` in OpenMP,
    `-fuse -overlap` in OpenCilk and Pthreads).
  - $p$ = 1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 16, 24, 32 on the three given graphs; 1, 4, 8, 15, 16 on
    `synth1M_w`, `synth1M_u` (`scripts/make_synthetic.py`) and `synthR_coPapersDBLP` (`coPapersDBLP` with its
    nodes renumbered at random, `scripts/make_renumbered.py`).
  - One sample = one process: a warm-up and 5 timed runs (`-t 5`), the median of each phase.
  - Two stages: 10 samples per point; then, decided once, as many more as each point needs for the 95%
    confidence interval of its median to be within ±5%, up to 30 in total, the same number for every point of
    the same graph and $p$ (`scripts/ci.py`, `scripts/need_runs.py`).
  - Rounds in an order that rotates; `scripts/envcheck.sh` before each graph of each round; 1 s pause after
    every run with $p > 16$; `GOMP_SPINCOUNT=3000000` for OpenMP.
- **Result:**
  - 5,413 processes, 348 points, 10–30 samples each; **328 points within ±5%, 20 unstable**.
    - Table 2 and Fig. 1: `results/timings/threads_2026-11-28ci_summary.txt` (`scripts/summarize_threads.py`),
    figures by `scripts/plot_threads.py`.
  - The bars of Fig. 1: every point has its 95% interval. On the three given graphs, 29 of the 234 points of the
    parallel versions have a half-width above 4% (the bars that are visible), among them all 15 unstable points
    of these graphs. The intervals of the phases (bottom row; computed by `plot_threads.py` from the raw file
    with `scripts/ci.py`) are wider, because the number of samples was chosen for the total: Pthreads, base,
    median half-width walk 1.9%, symmetrization 3.8%, $\beta$ 4.7%, centers 5.3%, attraction 5.8%, build 7.1%;
    the widest 55% (centers, a phase of 0.03–5.7 ms).
  - Speedup of each phase at 15 threads, base mode, all three versions, over the sequential gcc version: walk
    7.8–8.4× (all five graphs); $\beta$ 8.3–9.0× (weighted) and 1.0–1.6× (unweighted); attraction 2.9–4.1×;
    symmetrization 1.5–1.7× (`k49_norm_10NN`), 3.2× (`synth1M_w`), 2.0–2.8× (`com-Amazon`, `coPapersDBLP`),
    4.0–5.0× (`synth1M_u`); tree build 1.7–3.0×; centers 2.1–3.4×.
  - Cost per unit of work, sequential: attraction 2.15 / 3.87 / 1.89 ns per nonzero; walk 1.23 / 1.27 / 1.25 ns
    per interaction ([E9]) on `k49_norm_10NN` / `com-Amazon` / `coPapersDBLP`. On `coPapersDBLP` at 15 threads
    $\beta$, symmetrization and attraction take 47.5% of the total (sequentially 22.4%).
  - **15 or 16 threads:** 8 processes took more than twice the median of their point, 7 of them at 16 threads;
    7 of the 8 ran within two minutes of a check between rounds that found Windows busy (load ≥ 15%;
    `threads_2026-11-28ci.log`, and the times printed by `report_numbers.py E3`). In 34 of the 36 combinations of graph, version and mode, 15 is the best
    $p$, or the median of the best $p$ lies within the 95% confidence interval of the median at 15 threads; in
    the other two, 15 threads is 0.74% and 0.82% slower than the best.
  - Footnote of §5 (mean = mean over processes of the per-process means): `coPapersDBLP`, OpenMP, optimized,
    16 threads, 28 processes: median 96.4, mean 114.2, 100.6 without the one process above 2× the median; at 15,
    92.9 and 94.6. `k49_norm_10NN`, Pthreads, optimized, 16 threads: 8.21, 11.71, 10.77 without 4 processes;
    at 15, 6.98 and 7.14.
    - OpenMP, whose optimized mode is fusion alone, at 15 threads: optimized / base per round (median), 0.958 /
    0.972 / 0.838 on `k49_norm_10NN` / `com-Amazon` / `coPapersDBLP` (4.2%, 2.8% and 16.2% faster), 0.995 and
    0.998 on `synth1M_w` and `synth1M_u`.
  - Renumbered `coPapersDBLP`: sequential attraction 1.66× slower; total at 15 threads in base mode
    0.99–1.01× of the original; in optimized mode 1.19–1.32× (fusion and overlap lose the locality), within 7%
    of its own base mode (`threads_2026-11-28ci_renumber.txt`, `scripts/plot_renumber.py`).
- **Data:** `results/timings/threads_2026-11-28ci.csv` (one row per process), `..._summary.{csv,txt}`,
  `..._need.txt`, `..._renumber.txt`, `final_2026-11-28ci.log`; `python3 scripts/report_numbers.py E3`.

<a id="e4"></a>
## E4. What the optimized mode gives

- **Question:** how much do fusion and overlap save, each and together?
- **How:** `scripts/sweep_ablation.sh`, same session as [E3], same two-stage rule; Pthreads and OpenCilk; modes
  base, fuse, overlap, opt (both) in the same rounds; the three given graphs; $p$ = 8, 15, 16.
- **Baseline:** the base mode in the same round. Number = median over rounds of (opt / base).
- **Result at 15 threads:** Pthreads 20.8% / 2.6% / 24.2% faster on `k49_norm_10NN` / `com-Amazon` /
  `coPapersDBLP`; OpenCilk 7.2% / 3.9% / 24.4%. OpenCilk with 8 threads on `com-Amazon`: **3.4% slower**,
  slower in 8 of 10 rounds (Pthreads there: 2.8% slower, 6 of 10).
- **Data:** `results/timings/ablation_2026-11-28ci_{pthreads,cilk}{.csv,_summary.txt}`;
  `python3 scripts/report_numbers.py E4`.

<a id="e5"></a>
## E5. Exact sum against Barnes–Hut

- **Question:** below which $n$ is the exact $O(n^2)$ repulsion faster than Barnes–Hut?
- **How:** `scripts/sweep_crossover.sh` with `scripts/crossover.c` (`make crossover`), same session as [E3];
  the first $n$ points of $Y_0$ of `k49_norm_10NN`, $n$ = 500 to 38,547; all versions; $p$ = 1 and 15; 10–15
  rounds. Barnes–Hut here = tree build + centers + walk, timed by `crossover.c` (so 21.9 ms sequentially, while
  the separate phases of Table 2 add up to 22.6).
- **Result:** the exact sum wins below $n \approx$ 1,418–1,793 (every version, 1 or 15 threads). On all
  38,547 points Barnes–Hut is 13.3× faster sequentially (21.9 against 291.0 ms) and 14.9× with 15 threads
  (Pthreads, 3.05 against 45.4 ms).
- **Data:** `results/timings/crossover_2026-11-28ci{.csv,.txt}` (`scripts/summarize_crossover.py`),
  `figures/crossover.pdf` (`scripts/plot_crossover.py`); `python3 scripts/report_numbers.py E5`.

<a id="e6"></a>
## E6. Correctness and agreement

- **Question:** how far is each version from the reference results, and from the other versions?
- **How:** `scripts/make_outputs.sh` (every version, 15 threads, base and optimized, `-o`) and
  `scripts/agreement.py`, same session as [E3]. Errors as defined in the assignment.
- **Result:** Table 1. The errors against the reference are the same in every version, except $F^{attr}$ on
  `com-Amazon`: 3.44e-15 with gcc, 4.30e-15 with clang. Between versions: $\beta$ bit for bit; $F^{attr}$ bit
  for bit with the same compiler except OpenCilk against sequential clang on `k49_norm_10NN` (7.8e-16) and
  `synth1M_w` (4.9e-17), and ≤ 1.87e-15 between gcc and clang; $F^{rep}$ and $Z$ ≤ 4.27e-14.
- **Data:** `results/outputs/agreement_2026-11-28ci.{txt,csv}`, `results/outputs/seq/`;
  `python3 scripts/report_numbers.py E6`; `python3 scripts/check_outputs.py results/outputs/seq`.

<a id="e7"></a>
## E7. Prediction for `coPapersDBLP`

- **Question (asked by the assignment):** predict the time of each phase on the largest graph before running it.
- **How:** the prediction was written in `NOTES.md` ("Προβλέψεις") from the times of the other two graphs and
  committed (`8cc95a6`, 2026-11-20 15:51:36) before `coPapersDBLP` was timed at all; then
  `./build/tsne_seq data/coPapersDBLP -tree adaptive -t 9` (code of `99ca7a8`, on AC power), medians of 9
  runs after a warm-up, committed at 15:53:43 (`b55abcd`).
- **Independent record of the order:** on 2026-11-30 the commits were rewritten to change the e-mail address
  (same content and dates, new ids). GitHub recorded the push of the prediction at 2026-11-20 13:51:36 UTC as
  `4f3e611` (now `8cc95a6`), and of the measurement at 13:53:44 UTC as `bed880f` (now `b55abcd`), on the Activity
  page of the repository.
- **Result:** Table 3: predicted 691 ms, measured 583 ms (+19%), including 1.7 ms for the final sum. The
  "all weights equal" test reads 239 MB ([E8]) at about 0.5 ns per weight (16.4 ms); the attraction cost
  2.17 ns per nonzero in this measurement (66.1 ms / 30.5 M; with the final code 1.89, [E3]).
- **Data:** `results/timings/prediction_coPapersDBLP.csv`, `NOTES.md` (prediction and comparison, per phase).

<a id="e8"></a>
## E8. Properties of the graphs

Computed from `data/*.mat` by `python3 scripts/report_numbers.py E8` (no timing):

| | `k49_norm_10NN` | `com-Amazon` | `coPapersDBLP` |
|---|---|---|---|
| $n$ | 38,547 | 334,863 | 540,486 |
| nonzeros of $W$ (2 × edges) | 618,158 | 1,851,744 | 30,491,458 |
| degree min / median / max | 10 / 14 / 551 | 1 / 4 / 549 | 1 / 34 / 3,299 |
| uniform rows | 11.5% | 100% | 100% |
| nonzeros in rows with $d_i > u$ | 92.8% | 29.2% | 98.1% (239 MB of weights) |
| median $\lvert i-j \rvert$ of the nonzeros | 11,245 | 96,362.5 | 70 |
| points that share their position with another | 0% | 13.1% | 60.6% |

`synth1M_w`: $n$ = 10⁶, 20 M nonzeros, weighted, maximum degree 9,293, no locality; `synth1M_u`: 6 M nonzeros,
unweighted (`scripts/make_synthetic.py`; not in git).

<a id="e9"></a>
## E9. Interactions per point

- **Question:** how many cells and points does one point of the walk interact with?
- **How:** `prototypes/walk_stats.c` (built against `8cc95a6`), 2026-11-20; it counts, for every point, the
  accepted cells and the points summed directly ($\theta$ = 0.5, $m$ = 16), and also gives the median
  $\lvert i-j \rvert$ of [E8].
- **Result:** on average 460 / 583 / 591 per point on `k49_norm_10NN` / `com-Amazon` / `coPapersDBLP`
  (`com-Amazon` 368 cells + 216 points, `coPapersDBLP` 392 + 199). Recorded at the time (`NOTES.md`, 20/11);
  the program only reads the data and can be run again.

<a id="e10"></a>
## E10. Trees: Morton order, quads, leaf size, fixed or adaptive

**(a) Morton order of the points in the walk** (2026-11-17, code `ada358c`, sequential, walk checking cells
one by one, before quads):
- Baseline: the same walk visiting the points in input order, same tree.
- Result: `k49_norm_10NN` 71 → 41 ms (**1.7×**), `com-Amazon` 1,068 → 470 ms (**2.3×**), with both trees.
- Recorded at the time: `git show ada358c:CLAUDE.md`, "Σειρά επίσκεψης των σημείων".

**(b) Quads with AVX2** (2026-11-18, `prototypes/walk_quads.c` built against `ada358c`, OpenMP
`schedule(dynamic, 256)`, variants alternating):
- Baseline: the scalar walk that tests the cells one by one, **already in Morton order**, same $m$.
- Walk, ms (F = fixed, A = adaptive; 1 = cells one by one, 4 = quads; $m$ = 16):

  | | $p$ | F1 | F4 | A1 | A4 | A1 / A4 |
  |---|---|---|---|---|---|---|
  | `k49_norm_10NN` | 1 | 44.3 | 21.7 | 39.5 | 21.0 | 1.9× |
  | | 8 | 7.8 | 3.8 | 7.3 | 3.7 | 2.0× |
  | | 16 | 7.2 | 2.8 | 7.1 | 3.5 | 2.0× |
  | `com-Amazon` | 1 | 535 | 248 | 467 | 249 | 1.9× |
  | | 8 | 91.4 | 42.6 | 82.1 | 41.3 | 2.0× |
  | | 16 | 65.8 | 31.9 | 64.3 | 32.8 | 2.0× |

  The adaptive tree gains **1.9–2.0×**, the fixed one 2.0–2.6×. The gains of (a) and (b) multiply: on
  `k49_norm_10NN` the sequential walk went from about 71 to 21 ms.
- Recorded at the time: `git show 35ef97a:CLAUDE.md`, "Walk με quads + AVX2".

**(c) Leaf capacity $m$, and fixed or adaptive** (2026-11-19, `scripts/sweep_trees.sh`, code `5b26876`,
sequential, medians of 5 whole runs after a warm-up):
- Adaptive walk with $m$ = 8 / 16 / 32 / 64: 24.3 / 21.5 / 20.7 / 24.3 ms (`k49_norm_10NN`), 272.2 / 248.8 /
  248.4 / 277.4 ms (`com-Amazon`): 32 as fast as 16, 64 slower.
- Best fixed against best adaptive walk: 20.6 / 20.7 ms and 246.9 / 248.4 ms; `coPapersDBLP` ([E7] run): walk
  424.8 / 423.0 ms, build 21.3 / 20.5 ms. A tie on the three graphs; with threads too (`NOTES.md`, 19/11:
  `com-Amazon`, 8 threads, whole repulsion 45.6 / 44.7 ms).
- Data: `results/timings/trees_quads_seq_*.csv`, `prediction_coPapersDBLP.csv`;
  `python3 scripts/report_numbers.py E10`. (The older `trees_seq_*.csv`, 17/11, are the same sweep without quads.)

<a id="e11"></a>
## E11. A crowded blob of points

- **Question:** the fixed and adaptive trees tie on the three graphs; what if many points crowd into a small
  region?
- **How (2026-11-20):** (a) `prototypes/clustered.c` (built against `ac447fb`): 10% of the points of
  `com-Amazon` moved into a blob 0.1% of the side wide, sequential walk. (b) `prototypes/par_hybrid.c` (built
  against `1d20b1e`): three slightly shifted copies of the points of `com-Amazon` (10⁶ points), again with 10%
  in a blob; whole repulsion (build + centers + walk), the best build of each tree.
- **Baseline:** the fixed tree.
- **Result:** (a) walk: fixed 270 → **644 ms** with the blob (one leaf holds 7,616 points), adaptive **290 ms**
    (2.2×). (b) sequential: fixed **4,297**, adaptive **1,026** ms (4.2×); 16 threads: **685** against **144** ms
  (4.8×).
- **Hybrid tree** (proposed by the author; `prototypes/par_hybrid.c`): a dense grid on top, adaptive cells below,
  two ways to build it, two grid sizes. Same forces as the adaptive tree, and a tie with it at every number of
  threads from 1 to 16 (whole repulsion within ±3%, build within ±15%); on the million points with a blob
  **1,035** ms sequentially and **141** ms at 16 threads, against 1,026 and 144 for the adaptive tree. Rejected:
  more complex for no gain.
- Recorded at the time: `NOTES.md`, "Υβριδικό δέντρο; (2026-11-20)".

<a id="e12"></a>
## E12. Rule for the parallel symmetrization

- **Question:** in parallel, when do per-block cursors beat a binary search for $p_{i|j}$?
- **How:** `prototypes/sym_rule.c` (headers of `af03ac2`), 2026-11-25 23:54 – 11-26 00:05 (power mode probably
  "Balanced"; the comparison is paired inside the run); 10 weighted graphs: `k49_norm_10NN`, `com-Amazon` and
  `coPapersDBLP` with random weights, 7 synthetic graphs of 40 k to 10⁶ nodes and degree 16–50;
  $p$ = 1, 2, 4, 6, 8, 12, 16. `prototypes/sym_rule_eval.py` scores selection rules.
- **Baseline:** the faster of the two methods at each (graph, $p$).
- **Result:** "cursors when $2p \le$ the mean degree of the non-uniform rows" is on average **2.9%** from the
  faster (worst case **66%**: random graph of 40 k nodes, degree 16, $p$ = 12, where the rule picks the binary
  search, 2.84 ms, and the cursors take 1.71 ms, so 1.1 ms lost); always binary search 97.6%, always cursors
  7.5%. Other forms of the rule: cursors when $kp \le$ the degree with $k$ = 1 / 1.5 / 2.5 / 3: 6.8% / 4.8% /
  4.2% / 8.5%; when $p \le$ 4 / 6 / 8 / 12: 16.1% / 8.6% / 4.5% / 4.5%. A second run on 7 graphs (26/11): 1.6% (worst 45%); a per-row choice: 24.5%, rejected.
- **Data:** `prototypes/sym_rule_2026-11-25.txt`, `prototypes/sym_rule_perrow_2026-11-26.txt`;
  `python3 prototypes/sym_rule_eval.py prototypes/sym_rule_2026-11-25.txt`.

<a id="e13"></a>
## E13. Rule for the chunk size

- **Question:** does "1024 / mean degree rows per chunk, 64 points in the walk, at most $n/8p$" beat a fixed
  chunk?
- **How:** `prototypes/grain_bench.c` (working tree after `3dcd790`), 2026-11-26, performance mode; the
  repository's OpenMP and OpenCilk row phases and walk; 7 graphs (the three given and 4 synthetic of 10⁶ nodes,
  degree 2–32); $p$ = 8 and 16; `TSNE_GRAIN` = 64 / rule / 16 / 256. Ranges are min–max over the runs.
- **Baseline:** a fixed chunk of 64.
- **Result (row phases):** OpenMP: the rule is 9.6–16.0% faster in 4 of the 14 cases (3 of them beyond the
  noise) and never slower beyond the noise (at most +6.5%, `com-Amazon`, 16 threads, within the noise). OpenCilk:
  all within the noise. The machine costs behind the rule (`NOTES.md`, 26/11, recorded at the time): handing
  out a chunk ~20 ns, ~2 ns of work per nonzero.
- **Data:** `prototypes/grain_rule_2026-11-26.txt`; `python3 scripts/report_numbers.py E13`. (The sweep of chunk
  sizes 1–4096, `results/timings/grain_*.csv`, ran in "Balanced" mode.)

<a id="e14"></a>
## E14. Static or dynamic split

- **How:** `scripts/sweep_omp.sh`, OpenMP, code `2811f52` (2026-11-24, power mode not checked); splits static,
  dynamic 16 / 64 / 256, guided, equal nonzeros.
- **Result:** walk of `coPapersDBLP` at 16 threads: static **57.8 ms**, the others **43.3–48.4 ms**.
- **Data:** `results/timings/omp_split_2811f52_*.csv` (its `cursors` columns are invalid: a bug of that time);
  `python3 scripts/report_numbers.py E14`.

<a id="e15"></a>
## E15. Per-thread profile

- **How:** `make pthreads_prof`, 2026-11-26; time of every thread in every phase; `scripts/summarize_profile.py`.
- **Result:** `coPapersDBLP`, 15 threads: the idle time at the end of a phase is at most 0.6% ($\beta$ 0.06 of
    11 ms, symmetrization 0.12 of 20, attraction 0.07 of 18, walk 0.08 of 48), so work stealing could gain < 1%.
  It also showed that the prefix sum of the radix sort, then computed by thread 0 alone, took about 0.55 ms per run
  on `k49_norm_10NN` at 15–16 threads, half of the tree build, with the other threads waiting (fixed in [E17]).
- **Data:** `results/profile/2026-11-26/`; numbers recorded in `CLAUDE.md` (26/11).

<a id="e16"></a>
## E16. Non-temporal stores

- **How:** `prototypes/sym_nt.c` (working tree of 2026-11-24, after `4042967`): the symmetrization writing $P$
  with non-temporal stores, then the attraction, 1–16 threads.
- **Baseline:** normal stores.
- **Result:** `coPapersDBLP`, 8 threads: symmetrization + attraction **57.6 → 36.6 ms**; with 1 thread slower on
  `com-Amazon`, so only the parallel versions use them. Recorded at the time (`CLAUDE.md`, table of decisions).
  The write bandwidths of [E1] show why.

<a id="e17"></a>
## E17. Parallel prefix sum of the radix sort

- **How:** 2026-11-27, 5 rounds, all three versions, old (thread 0 computes the prefix sums of all histograms)
  against new (every thread a share of the digits).
- **Result:** tree build of `k49_norm_10NN` at 15 threads: **−53% / −57% / −59%** (OpenCilk / OpenMP / Pthreads,
  0.82–0.88 → 0.35–0.41 ms); on `coPapersDBLP` −2% to −16%. The tree is identical.
- **Data:** `results/timings/radix_prefix_ab_2026-11-27.csv`; `python3 scripts/report_numbers.py E17`.

<a id="e18"></a>
## E18. Thread pool and waiting

- **Pool** (`scripts/pool_bench.c`, `make pool_bench`, 2026-11-27, 3 runs): an empty parallel job in our pool
  costs 0.37–0.40 / 0.55–0.58 / 0.57–0.81 μs at 8 / 15 / 16 threads; `pthread_create` + `join` 315–437 /
    651–718 / 695–718 μs. A barrier of the pool costs 0.32–0.36 μs at 15–16 threads with spinning, 119–130 μs with
  `pthread_barrier` and 209–225 μs with spin 0 (the threads sleep). With 17–44 parallel jobs per gradient (recorded in `CLAUDE.md`, 27/11), creating the
  threads every time would cost about 12 ms (`k49_norm_10NN`) to 31 ms (`coPapersDBLP`) at 16 threads.
- **Pthreads waiting** (`scripts/sweep_pthreads.sh`, 5 rounds): spin for 10 ms, then sleep, is within 5% of the
  best in 11 of 12 cases at $p \le 16$; sleeping at once is 10–75% slower; for $p$ = 24, 32 a `pthread_barrier`
  is best in 6 of 6.
- **OpenMP waiting** (`scripts/sweep_omp_wait.sh`, 4 rounds): `GOMP_SPINCOUNT=3000000` within 5% of the best in
  7 of 9 cases, the default in 6 of 9; `OMP_WAIT_POLICY=passive` 10–60% slower.
- **Data:** `results/timings/pool_bench_2026-11-27.csv`, `pthreads_wait_2026-11-27.csv`, `omp_wait_2026-11-27.csv`;
  `python3 scripts/report_numbers.py E18`; the counts above from `scripts/summarize_pthreads.py`.

<a id="e19"></a>
## E19. Rule for fusion

- **Question:** when does one pass over $P$ (symmetrization and attraction fused) beat two?
- **How:** `scripts/sweep_fuse.sh`, `scripts/summarize_fuse.py`, 2026-11-27, three studies, 22 graphs (the given
  ones, synthetic graphs of 200 k–1 M nodes with and without weights, the renumbered `coPapersDBLP`), OpenMP and
  OpenCilk, $p$ = 1–15, 3 rounds.
- **Baseline:** two passes, in the same rounds (480 paired comparisons).
- **Result:** the rule "fuse when $W(1-\lambda) \le c(p)\cdot L3$" ($W$ the randomly read bytes, $\lambda$ the
  locality, $c$ from 0.45 at $p$ = 1 to 0.85 at 16) is on average 1.8% from the better of the two and slower than
  two passes once (+12%); the earlier rule was 5.6% and slower 27 times (up to +43%).
- **Data:** `results/timings/fuse_study_2026-11-27{,_part2,_layout}.{csv,txt}`,
  `fuse_study_2026-11-27_findings.txt`.

<a id="e20"></a>
## E20. Overlap

- **(a) OpenMP with nested teams** (`prototypes/overlap.c`, 2026-11-26, performance mode): `coPapersDBLP`,
  16 threads; the overlap alone in its process took **147–166 ms** ($k_A$ = 4–10), against **119–122 ms**
  without overlap; libgomp created ~158 threads per run (the repository's binary: 15 in total). Tasks were not
  tried. Data: `prototypes/overlap_2026-11-26.txt`.
- **(b) $\beta$ inside branch A or first** (OpenCilk, 2026-11-27, 4 rounds): with $\beta$ inside branch A, i.e.
  running next to the tree and walk, fusion + overlap was **1.09×** the time of fusion alone on `k49_norm_10NN`
  at 6 and 8 threads (faster in 0 of 4 rounds); with $\beta$ first, 1.02× and 0.99×. Data:
  `results/timings/ablation_2026-11-27_cilk_overlap_compare.txt`, `cilk_ov_beta_first_2026-11-27_summary.txt`.
- **(c) $k_A$ = round($p$/4)** (Pthreads): `results/timings/pthreads_overlap_2026-11-27.csv`; within 0–6% of the
  best $k_A$ on `coPapersDBLP`.

<a id="e21"></a>
## E21. Propagation blocking

- **Before** (2026-11-27, `scripts/sweep_synth.sh`, 3 rounds): on `synth1M_w`, Pthreads, 15 threads, total
  586 ms, of which the symmetrization 327–365 ms (sequentially 433: **1.2–1.3×**, about 60% of the total).
  Data: `results/timings/synth_2026-11-27.csv`.
- **Prototype** (`prototypes/symblock.c`, 27/11): 9 graphs, $p$ = 1–15, bins of 16–4096 rows. Blocking won on
  `synth1M_w` (0.40–0.46 of the time without it at $p \ge 4$) and lost where the data fit in L3 or have locality:
  1.1–3.3× slower on `k49_norm_10NN`, a 50 k graph, `synthC5h` and every unweighted graph
  (`prototypes/symblock_2026-11-27.txt`). The rule was
  checked against the prototype's measurements on 15 graphs, 3 of them not used to make it
  (`prototypes/symblock_rule.py`, `symblock_rule_2026-11-27.txt`, `symblock_oos_2026-11-27.csv`).
- **In the repository** (2026-11-28 ~00:00, before [E3], optimized mode, 3 rounds; rule against
  `TSNE_SYMBLOCK=never`, paired): total at 15 threads OpenMP 588.6 → 373.3 (−36.6%), OpenCilk 617.3 → 379.7
  (−38.5%), Pthreads **535.5 → 338.9 ms (−36.7%)**; sequential equal; at 2 threads −8 to −9%. In [E3] the same
  Pthreads point measured 366 ms (another session). $P$ is bit-identical.
- **Data:** `results/timings/symblock_2026-11-28{,b}_summary.txt`.

<a id="e22"></a>
## E22. Tiling of the exact sum

- **Prototype** (`prototypes/direct_tiled.c`, built against `6c13808`, 2026-11-27, OpenMP, all 38,547 points
  of `k49_norm_10NN`, 2 rounds): blocks of 64 rows (the chunk of work of one thread, not varied) × chunks of
  $C$ points. Medians, ms:

  | $p$ | no tiling | $C$ = 256 | 512 | 1,024 | 2,048 |
  |---|---|---|---|---|---|
  | 1 | 283.3 | 288.3 | 289.4 | 314.9 | 360.5 |
  | 8 | 101.0 | 58.1 | 56.4 | 62.1 | 74.9 |
  | 15 | 82.7 | 45.6 | 47.6 | 52.2 | 58.2 |
  | 16 | 76.9 | 44.9 | 48.0 | 52.2 | 57.7 |

  Data: `prototypes/direct_tiled_2026-11-27.csv`.
- **How (in the repository):** `scripts/sweep_direct_tile.sh`, `scripts/summarize_direct_tile.py`, 2026-11-27, 3 rounds; the first
  $n$ = 8,000, 16,000 and 38,547 points of `k49_norm_10NN`; all versions; without tiling, with the rule (blocks
  of 64 rows × chunks of $C$ = L1/128 = 256 points), and $C$ = 128 and 512.
- **Result:** all 38,547 points at 15 threads: **73.5–90.4 → 45.9–49.5 ms** (OpenCilk 73.5 → 49.5, OpenMP 87.2 →
  48.9, Pthreads 90.4 → 45.9), i.e. **5.8–6.2×** faster than the sequential tiled sum (285.5 ms); never slower
  beyond the noise, except +3% at $n$ = 16,000, OpenMP, 1 thread, against $C$ = 512 (a check with 12 rounds
  at $n$ = 8,000 and 16,000 found no such case).
- **Data:** `results/timings/direct_tile_2026-11-27{,_check}_summary.txt`.

<a id="e23"></a>
## E23. The bug: a slow symmetrization

- **How (2026-11-17):** sequential alternatives for finding $p_{i|j}$, timed (best of 15).
- **Result:** the binary search of $(j, i)$ in row $j$ cost **19 ns per nonzero** on `k49_norm_10NN` (a linear
  pass with cursors: 1.9 ns) and **39 ns** on `com-Amazon` (with the shortcut for uniform rows: 4.3 ns), 10–12
  times as much as the whole attraction. With the shortcut and the cursors, the symmetrization went 11.7 →
  2.0 ms (`k49_norm_10NN`) and **72.7 → 4.0 ms** (`com-Amazon`).
- Recorded at the time: `NOTES.md` ("Bugs", "Λάθη του AI", 17/11).

<a id="e24"></a>
## E24. A function call per row

- **How (2026-11-17):** `prototypes/attr_variants.c` (built against `0caa9af`) and the repository's attraction.
- **Result:** with the code of one row as a function in another file (no inlining), the attraction was **6%**
  slower on `k49_norm_10NN` and **18%** on `com-Amazon` than with a `static inline` function in a header.
- Recorded at the time: `NOTES.md` ("Λάθη του AI", 17/11).

<a id="e25"></a>
## E25. The run that comes before

- **Result (2026-11-28):** a run with 1 thread right after a run with 32 threads (more than the 16 hardware
  threads) was 10–25% slower: OpenCilk `k49_norm_10NN` with 1 worker 63–72 ms against 55–58 alone, sequential
  61–65 against 54–54.5 (4 pairs). No difference after 16 threads, or with a 1 s pause; none on the larger
  graphs, whose reading hides it. Hence the 1 s pause after $p > 16$ in [E3].
- Recorded at the time: `NOTES.md` ("Εύρημα μέτρησης", 28/11).

<a id="e26"></a>
## E26. 200 iterations in one process

- **Result (2026-11-28 ~02:40):** `k49_norm_10NN`, OpenMP, base, 16 threads, 12 processes × 200 gradients: the
  median of the 200 iterations was 13.6 and 10.1 ms in two of the 12 processes, while every process also had
  fast iterations (minimum 7.7–7.9 ms). A slow state can last many iterations, so the mean matters for a full
  t-SNE.
- Recorded at the time: `CLAUDE.md` and `NOTES.md` ("Πόσες μετρήσεις", 28/11).

<a id="e27"></a>
## E27. Antivirus and sleep

- **Antivirus (2026-11-27):** when the laptop was idle, the screen saver started and the antivirus scanned with
  ~370% CPU (about 4 CPUs; Windows load ~40%): the parallel runs were 70% to 3× slower, the sequential ~5%.
- **Sleep (2026-11-27):** with the lid closed the laptop entered Modern Standby, and the vendor's software then
  suspended it from 03:28 to 09:49, in the middle of a sweep.
- These are the reasons for the checks of `scripts/envcheck.sh` ([E3]). Recorded at the time: `CLAUDE.md`
  ("Παγίδες").
