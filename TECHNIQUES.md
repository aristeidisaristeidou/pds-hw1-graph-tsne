# Techniques used in the code

The report names many techniques in a few words. This file explains each one: what it is, how it works with a
small example, what it gains, what it costs or where it stops working, where it is in the code, and which
experiment of [`EXPERIMENTS.md`](EXPERIMENTS.md) measured it ([E#]). Paths are under `src/` unless stated.
`<version>` is one of `seq`, `openmp`, `cilk`, `pthreads`.

Contents:
[Graph and P](#graph-and-p) ·
[CSR](#csr) · [bisection](#bisection) · [uniform rows](#uniform-rows) · [cursors](#cursors) ·
[propagation blocking](#propagation-blocking) · [gather](#gather) · [inlining](#inlining) ·
[Quadtree and walk](#quadtree-and-walk) ·
[fixed or adaptive tree](#quadtree) · [Morton keys](#morton) · [Morton order](#morton-order) ·
[radix sort](#radix-sort) · [prefix sum](#prefix-sum) · [quads](#quads) ·
[SIMD and AVX2](#simd) · [Barnes–Hut criterion](#bh-criterion) · [exact sum](#exact-sum) · [tiling](#tiling) ·
[Parallel work](#parallel-work) ·
[chunks](#chunks) · [static, dynamic and guided splits](#splits) · [work stealing](#work-stealing) ·
[thread pool](#thread-pool) · [spinning and sleeping](#spin-wait) · [barriers](#barriers) · [false sharing](#false-sharing) ·
[reductions](#reduction) · [non-temporal stores](#non-temporal) · [fusion](#fusion) · [overlap](#overlap) ·
[The machine](#the-machine) ·
[SMT](#smt) · [memory hierarchy](#memory-hierarchy) · [locality](#locality) ·
[Measuring](#measuring) ·
[warm-up and whole runs](#warm-up) · [confidence interval of the median](#ci-median) ·
[median and mean](#median-mean) ·
[floating-point order](#fp-order) · [compiler flags](#compiler-flags)

---

## Graph and P

<a id="csr"></a>
### Compressed sparse row (CSR)

- **What:** a sparse matrix stored as three arrays: `ptr` (where each row starts), `idx` (the column of each
  nonzero) and `val` (its value).
- **Example:** $W = \begin{pmatrix} 0&2&0\\ 2&0&1\\ 0&1&0 \end{pmatrix}$ gives `ptr = [0, 1, 3, 4]`,
  `idx = [1, 0, 2, 1]`, `val = [2, 2, 1, 1]`; row 1 is `idx[1..2] = {0, 2}`. $W$ is symmetric, so every edge
  is stored twice, as $(i,j)$ and $(j,i)$: nonzeros = 2 × edges.
- **Pros:** a row is contiguous, so a pass over all rows reads memory in order; 32-bit indices halve the bytes
  of `idx` against 64-bit ones.
- **Cons:** finding the entry $(j,i)$ inside row $j$ needs a search or extra bookkeeping ([cursors](#cursors));
  32-bit indices limit $n$ to $2^{31}$.
- **Code:** `common/tsne.h` (`csr_t`), built from the `.mat` file by `common/main.c`.

<a id="bisection"></a>
### Bisection for $\beta_i$

- **What:** each row needs the $\beta_i$ for which the entropy of $p_{j|i}$ equals $\log\min(u, d_i)$; the
  entropy falls as $\beta$ grows, so a bisection finds it (as the assignment asks).
- **How:** start at $\beta = 1$ and double it (2, 4, 8, …) until the target is bracketed, then halve the
  interval, at most 100 steps, until $|H - \text{target}| < 10^{-5}$. The entropy needs two sums over the row,
  $S = \sum_j e^{\beta l_j}$ and $T = \sum_j l_j e^{\beta l_j}$ with $l_j = \log(w_{ij}/\max_k w_{ik})$
  computed once; then $H = \log S - \beta T/S$. One step = one pass of `exp` over the row.
- **Pros:** the logarithms are taken once, so a step costs only `exp`; with `-ffast-math` the compiler calls a
  vector `exp` (4 values per instruction), 62 → 28 ms on `k49_norm_10NN` with the same $\beta$ (`NOTES.md`,
  17/11).
- **Cons:** tens of steps per row; it is the largest phase on weighted graphs (but it scales like arithmetic,
  8.3–9.0× [E3]).
- **Code:** `common/bisect.c`.

<a id="uniform-rows"></a>
### Uniform rows

- **What:** a row with $d_i \le u$ neighbours, or with all its weights equal, has $p_{j|i} = 1/d_i$ for every
  $j$ (assignment). We store only `unif[i]` $= 1/d_i$ and nothing per nonzero.
- **Pros:** no bisection and no writes for these rows; every row of the two unweighted graphs is uniform.
  Later phases read `unif[j]` instead of searching for $p_{i|j}$.
- **Cons:** the test "all weights equal" still reads every weight of a long row (239 MB on `coPapersDBLP`
  [E7], [E8]).
- **Code:** `common/kernels.h` (`prow_conditional`).

<a id="cursors"></a>
### Cursors for the symmetrization

- **What:** $P_{ij} = (p_{j|i} + p_{i|j})/2n$ needs $p_{i|j}$, which is the entry $(j,i)$ of row $j$. Instead
  of searching row $j$ for column $i$, every row $j$ keeps a cursor.
- **How:** the rows are processed in increasing $i$, and the columns of every row are sorted. So the rows that
  need row $j$ come in the same order as the columns of row $j$, and the entry wanted is always the next one:
  `cursor[j]++`. Example: row 5 has columns {1, 4, 7}; rows 1, 4, 7 ask it in that order and find positions 0,
  1, 2.
- **Pros:** $O(1)$ per nonzero instead of $O(\log d_j)$, and the search of the first version cost 10–12 times
  the whole attraction ([E23]).
- **Cons:** in parallel each block of rows starts in the middle, so every block needs its own starting cursors:
  $O(np)$ memory and an extra counting pass. Hence the rule: cursors when $2p \le$ the mean degree of the
  non-uniform rows, otherwise binary search ([E12]).
- **Code:** `common/kernels.h`, `<version>/pmatrix.c`.

<a id="propagation-blocking"></a>
### Propagation blocking

- **The problem it solves:** the [symmetrization](#cursors) needs, for every nonzero $(i, j)$, the value
  $p_{i|j}$, which is stored in row $j$. Take a row with neighbours 3, 40,018 and 912,345: it needs one value from
  each of these three rows, which lie far apart in memory. If the graph has [locality](#locality), the neighbours
  of consecutive rows are close, and those rows are already in the cache. Without locality they can be anywhere:
  on `synth1M_w` the values take 20 M × 8 bytes = 160 MB, ten times the L3, so almost every lookup misses the
  cache and waits for main memory. More threads do not help much, because they all wait for memory: before
  blocking, this phase scaled only 1.2–1.3× at 15 threads and took ~60% of the total time ([E21]).
- **The idea** (Beamer et al., IPDPS 2017): instead of fetching ("pulling") each value from a random place, first
  send ("push") every value to where it is needed, sorted by destination, like sorting letters by postcode
  before delivering them. The destination rows are split into $B$ *bins*.
  1. **Count:** how many values each block of source rows sends to each bin, then a [prefix sum](#prefix-sum)
     that gives where each (block, bin) writes.
  2. **Scatter:** the rows $j$ are read in order, and each value $p_{i|j}$ is appended, together with $i$, to the
     bin of the row $i$ that needs it. Each bin is written sequentially, which is fast.
  3. **Place:** one bin at a time. A bin holds few rows, so its part of $P$ fits in L2, and every value goes to its
     place without a cache miss. The values reach each row in order, so one cursor per row is enough.

  The random reads have become sequential passes, and $P$ is bit-identical to the result without blocking.
- **Size of a bin:** $B = 32\,\mathrm{nnz}/\mathrm{L2}$ bins, so that the data of one bin (about 32 bytes per
  value) are about the size of L2.
- **When (the rule):** blocking adds a pass over memory and writes the bins, so it loses wherever the values already
  fit in the cache or have locality: 1.1–3.3× slower in a prototype ([E21]). It is used only when both hold:
  - $8\,\mathrm{nnz}'(1-\lambda) > \mathrm{L3}$: the values that would be read at random do not fit in L3.
    $\mathrm{nnz}'$ counts the nonzeros of the non-uniform rows (only those need a lookup), and $\lambda$ is their
    locality, measured on a sample of rows (0 for a randomly numbered graph);
  - $64\,p\,n' > \mathrm{L3}$: without blocking, each of the $p$ blocks of rows keeps about one cache line (64
    bytes) for each of the $n'$ non-uniform rows it reads; if all of them fit in L3, there are no misses to save.
    This condition came from a measurement with 1 thread, where blocking was 4–7% slower on two graphs of 200 k
    nodes.

  The rule chose correctly in every measurement of the prototype but one (+5%, 1 thread), and on 3 graphs that
  were not used to make it.
- **On the given graphs it is never used:** `k49_norm_10NN` is small (its values, about 5 MB, fit in L3), and on
  `com-Amazon` and `coPapersDBLP` every row is [uniform](#uniform-rows), so $p_{i|j} = 1/d_j$ needs no search in
  row $j$. It is there for an unknown graph: the assignment may ask for "a couple more graphs of about a million
  nodes, weighted or not".
- **Result:** on `synth1M_w` the symmetrization scales 3.2× instead of 1.2–1.3×, and the total time at 15 threads
  falls by 37–38% ([E21]).
- **Code:** `common/kernels.h` (`symblock_*`, `symblock_pays`), `<version>/pmatrix.c`.

<a id="gather"></a>
### Attraction as one pass with gathers

- **What:** $F^{attr}_i = \sum_j P_{ij}(y_i - y_j)/(1 + \|y_i - y_j\|^2)$ for every row, in one pass.
- **How:** $P$ is read in order (a stream); for each nonzero the point $y_j$ is fetched from wherever it is in
  memory (a *gather*).
- **Pros:** one pass, no conflicts between threads (each row writes only its own $F_i$).
- **Cons:** the gathers are random reads; their cost depends on [locality](#locality): 2.2 / 3.9 / 1.9 ns per
  nonzero on the three graphs ([E3]). Two other forms were slower (17/11, recorded in `NOTES.md` and
  `CLAUDE.md`): $(D - A)Y^T$ in two passes +48–65%, and scattering each edge to both ends +27% on `com-Amazon`.
- **Code:** `common/kernels.h`, `<version>/attraction.c`.

<a id="inlining"></a>
### Inlining the per-row code

- **What:** the code of one row is a `static inline` function in a header, so the compiler copies it into each
  loop instead of calling it.
- **Pros:** no call per row, and the compiler can optimize the row together with the loop. As a function in
  another file it cost 6% (`k49_norm_10NN`) to 18% (`com-Amazon`) in the attraction ([E24]).
- **Cons:** the header is compiled into every file that uses it.
- **Code:** `common/kernels.h`.

---

## Quadtree and walk

<a id="quadtree"></a>
### Fixed or adaptive quadtree

- **What:** both are the assignment's two choices. *Fixed*: a $2^L \times 2^L$ grid over the bounding square.
  *Adaptive*: split a cell only while it holds more than $m$ points, down to depth $D$.
- **Pros and cons:** on the three graphs both are equally fast ([E10]). When many points crowd into a small
  region, the fixed grid leaves thousands of points in one leaf, summed one by one, while the adaptive tree
    splits further: 2.2–4.8× faster ([E11]). The depth limit $D$ = 16 is needed because identical points (61% on
  `coPapersDBLP`) can never be separated.
- **A hybrid** (proposed by the author): a dense grid on top, adaptive cells below. It tied with the adaptive tree
  at every $p$, also with a blob ([E11]), so we kept the simpler adaptive tree.
- **Code:** `<version>/tree_adaptive.c`; the fixed tree only in `seq/tree_fixed.c`.

<a id="morton"></a>
### Morton (Z-order) keys

- **What:** a key that interleaves the bits of the cell column $x$ and row $y$ of a point.
- **Example:** $x = 3 = 011_2$, $y = 5 = 101_2$: key bits $y_2x_2\,y_1x_1\,y_0x_0 = 10\,01\,11_2 = 39$. Each pair
  of bits says in which quadrant the point lies at the next level, so the first $2l$ bits name its cell at level
  $l$. With $D$ = 16 levels the key has 32 bits.
- **Pros:** sorting the keys puts the points of every cell, at every level, next to each other, so the whole
  tree comes from one sort. The same order is then used to visit the points in the walk
  ([Morton order](#morton-order)).
- **Cons:** the points must be sorted (see [radix sort](#radix-sort)).
- **Code:** `common/bh.h` (`morton_key`, `spread_bits`).

<a id="morton-order"></a>
### Morton order or input order in the walk

- **Input order:** the points are visited as the nodes are numbered in the graph file: point 0, then 1, then 2,
  and so on. Two consecutive nodes can lie anywhere in the plane, so their walks go down different branches of
  the tree, and each walk brings other cells into the cache.
- **Morton order:** the points are visited in the order of their Morton keys, the order that the tree build has
  already produced. Consecutive points are close in the plane, so they open almost the same cells, which are
  still in cache from the previous point.
- **Result:** the sequential walk was 1.7× faster on `k49_norm_10NN` and 2.3× on `com-Amazon` than in input
  order ([E10]).
- **Cost:** none beyond the sort the tree needs anyway; a permutation (`perm`) gives the original index of each
  point, where its force is written.
- **Code:** `<version>/walk.c`, `common/bh.h`.

<a id="radix-sort"></a>
### Radix sort with per-thread histograms and a parallel prefix sum

- **What:** sort the 32-bit keys by 11 bits at a time (3 passes, 2048 buckets per pass).
- **How (one pass, in parallel):** each thread counts its own block of keys into its own histogram; prefix sums
  over all histograms give where each (bucket, block) starts; each thread moves its keys there. Taking the
  blocks in order makes the sort stable and identical to the sequential one.
- **Pros:** $O(n)$, no comparisons, and the tree is bit-identical in every version. Computing the [prefix sums](#prefix-sum) in parallel (each thread a share of the 2048 buckets) cut the build of `k49_norm_10NN` at 15 threads by
  53–59% ([E17]).
- **Cons:** three passes over memory with barriers between them; the build scales only 1.7–3.0× ([E3]).
- **Code:** `common/radix.h`, `<version>/tree_adaptive.c`.

<a id="prefix-sum"></a>
### Prefix sum

- **What:** from a list of counts, the position where each group starts, i.e. the sum of all the counts before
  it. Example: counts [3, 1, 2] give starts [0, 3, 4].
- **In the radix sort:** each of the $p$ blocks of keys has a histogram of 2048 counts, one per digit. The keys of
  block $b$ with digit $d$ go after all keys with a smaller digit, in any block, and after the keys with digit $d$
  of the blocks before $b$. These starts are one prefix sum over the 2048 × $p$ counts, taken digit by digit and,
  within a digit, block by block; this order keeps the sort stable.
- **In parallel:** at first thread 0 computed it alone while the others waited: about 0.55 ms per run on
  `k49_norm_10NN` at 15–16 threads, half of the tree build ([E15]). Now each thread takes a share of the digits,
  in two steps with a [barrier](#barriers) between them: (1) the total of each of its digits over all blocks;
  (2) from the totals of the shares before it, where its share starts, and then the start of every (digit, block)
  in it. The starts are exactly the sequential ones, so the tree is identical; the build of `k49_norm_10NN` at 15
  threads took 53–59% less time ([E17]).
- **Code:** `common/radix.h` (`radix_digit_totals`, `radix_digit_offsets`).

<a id="quads"></a>
### Quads

- **What:** the four children of a cell stored together in one 128-byte record: their centers of mass
  (`cx[4]`, `cy[4]`), numbers of points, where their points start, where their own children are, and their
  level (which gives their size).
- **Pros:** one record is exactly two cache lines, and the four children can be tested at once with
  [AVX2](#simd): the walk became 1.9–2.0× faster than testing cells one by one ([E10]).
- **Cons:** a more complex build, and empty children still take space.
- **Code:** `common/tsne.h` (`bhquad_t`), `common/bh.h` (walk).

<a id="simd"></a>
### SIMD, AVX2 and FMA

- **What:** *SIMD* instructions apply one operation to several values; *AVX2* registers hold 4 doubles; *FMA*
  computes $a \cdot b + c$ in one instruction, with one rounding.
- **How in the walk:** the 4 squared distances to the children of a quad are computed together, compared with
  the opening distance in one instruction (`_mm256_cmp_pd`), and a mask (`movemask`) says which children are
  far (summed at once) and which must be opened.
- **Pros:** up to 4 times the arithmetic per instruction.
- **Cons:** the code is less readable; no AVX-512 on this processor (Zen 3).
- **Code:** `common/bh.h`; `exp` in `common/bisect.c` (vectorized by the compiler).

<a id="bh-criterion"></a>
### The Barnes–Hut criterion

- **What:** a cell may be replaced by its center of mass when $r/d < \theta$, with $r$ the diagonal of the cell
  and $d$ the distance of the point from the center of mass (assignment; $\theta$ = 0.5).
- **How:** squared, $d^2 > r^2/\theta^2$; at level $l$ the side is $s = \mathrm{side}/2^l$ and $r^2 = 2s^2$, so
  the right side is computed once per level (`open2[l]`): no square root and no division in the walk.
- **Pros and cons:** a larger $\theta$ is faster and less accurate; with $\theta$ = 0.5 a point interacts with
  460–591 cells or points instead of $n - 1$ ([E9]), and the relative error of $F^{rep}$ is below $10^{-2}$
  (Table 1 of the report).
- **Code:** `common/bh.h` (`open_distances`, walk).

<a id="exact-sum"></a>
### The exact sum, each pair once

- **What:** the exact $O(n^2)$ repulsion, needed to check Barnes–Hut and to find where it stops paying ([E5]).
- **How:** each pair $(i, j)$ is visited once and its force is added to both points (equal and opposite). In
  parallel two threads may write the same point, so each thread adds into its own force array, and the arrays
  are summed at the end.
- **Pros:** half the arithmetic of visiting every pair twice.
- **Cons:** $p$ force arrays of $2n$ doubles, and a final sum over them.
- **Code:** `common/bh.h` (`direct_pairs_block`), `<version>/direct.c`.

<a id="tiling"></a>
### Tiling

- **What:** reorder loops so that a block of data is reused while it is in a fast cache.
- **How in the exact sum:** blocks of 64 rows × chunks of $C$ points; all 64 rows pass over a chunk before the
    next one. $C$ = L1/128 = 256 points (32 bytes each: $x, y, F_x, F_y$), so a chunk is 8 KB, a quarter of L1.
  $C$ was measured: 256 and 512 were the fastest, 1,024 and 2,048 slower ([E22]). The 64 rows are the block of
  work one thread takes, and were not varied.
- **Pros:** without tiling each row streamed all $n$ points from L3, and the sum stopped scaling once
  $32n$ bytes exceeded L2; with tiling 5.8–6.2× at 15 threads instead of 3.3–4.0× ([E22]).
- **Cons:** more loop code; no gain when everything already fits in L2 (small $n$).
- **Code:** `common/bh.h`.

---

## Parallel work

<a id="chunks"></a>
### Chunks and their size (grain)

- **What:** loops are cut into chunks; a thread takes a chunk at a time.
- **How:** a chunk of rows has $1024/\bar d$ rows (about 1000 nonzeros), a chunk of the walk 64 points, and no
  chunk is larger than $n/8p$, so every thread gets at least 8 chunks.
- **Why these sizes:** handing out a chunk costs ~20 ns and a nonzero ~2 ns of work, so 1000 nonzeros (~2 μs)
  make the cost of handing out ~1%; at least 8 chunks per thread let the faster threads take more.
- **Measured:** never slower than a fixed chunk of 64 beyond the noise, 10–16% faster in 4 of 14 cases
  ([E13]).
- **Code:** `openmp/split.h`, `cilk/grain.h`, `pthreads/grain.h`.

<a id="splits"></a>
### Static, dynamic and guided splits

How the iterations of a parallel loop are given to the threads (in OpenMP, `schedule(...)`).

- **Static:** before the loop starts, the iterations are cut into $p$ equal contiguous parts, one per thread. It
  costs nothing while the loop runs, but if some iterations cost more than others, the threads with the expensive
  parts finish last and the others wait for them.
- **Equal nonzeros:** also static, but every part has the same number of nonzeros instead of the same number of
  rows.
- **Dynamic:** the iterations are cut into chunks, and a thread takes the next free chunk whenever it finishes one.
  A shared counter does it: `atomic_fetch_add(&next, 1)` returns a chunk number that no other thread gets. OpenMP
  does the same with `schedule(dynamic, chunk)`; in OpenCilk, `cilk_for` over the chunks with
  [work stealing](#work-stealing) has the same effect.
- **Guided:** like dynamic, but the chunks start large (the remaining iterations divided by $p$) and shrink as the
  loop goes on, so there are fewer hand-outs. Built into OpenMP only.
- **What we use, and why:** dynamic, with the chunk sizes of [chunks](#chunks), in every version. The rows differ
  greatly in cost (degrees 1 to 3,299), and a static split was slower: the walk of `coPapersDBLP` at 16 threads
  took 57.8 ms static, against 43.3–48.4 ms with the other splits ([E14]). Guided was the fastest there (43.3 ms)
  but not at 8 threads (67.6 against 62.8 ms with dynamic chunks of 64), and Pthreads and OpenCilk have no
  built-in guided split.
- **Cost of dynamic:** ~20 ns per chunk, and the cache line of the counter moves between cores (hence chunks, not
  single rows).
- **Code:** `pthreads/pool.c` (`par_for`), `openmp/*.c` (`schedule(dynamic, ...)`), `cilk/grain.h`.

<a id="work-stealing"></a>
### Work stealing

- **What:** the scheduler of OpenCilk. Each worker keeps its own queue of tasks; an idle worker steals a task
  from the queue of another.
- **Pros:** balances irregular work with no shared counter; `cilk_for` splits a loop recursively, so idle
  workers steal large pieces first.
- **Cons:** we cannot tune how long idle workers wait. We did not add stealing to Pthreads: the per-thread
  profile showed at most 0.6% of idle time at the end of each phase ([E15]).
- **Code:** `cilk/*.c` (`cilk_for`, `cilk_spawn`).

<a id="thread-pool"></a>
### A pool of threads with teams (Pthreads)

- **What:** the threads are created once and wait for jobs, instead of `pthread_create` and `pthread_join`
  for every loop.
- **How:** a job is a function and a range of chunks; the main thread works as thread 0; a *team* is a subset
  of the threads, so that two jobs can run at the same time ([overlap](#overlap)).
- **Pros:** an empty job costs 0.6 μs at 15–16 threads, against ~0.7 ms to create and join the threads; with
  17–44 jobs per gradient that is 12–31 ms saved at 16 threads ([E18]).
- **Cons:** our own synchronization code, which had to be checked with ThreadSanitizer.
- **Code:** `pthreads/pool.c`, `pthreads/pool.h`.

<a id="spin-wait"></a>
### Spinning or sleeping while waiting

- **What:** a thread without work either *spins* (checks a flag in a loop, ready at once) or *sleeps* (the OS
  wakes it, which costs ~15 μs per thread in WSL2).
- **How:** our pool spins for 10 ms, then sleeps; with more threads than the 16 hardware threads, spinning
  steals CPU from threads that have work, so it waits in a `pthread_barrier`. OpenMP:
  `GOMP_SPINCOUNT=3000000` makes libgomp spin longer.
- **Measured:** spin 10 ms within 5% of the best in 11 of 12 cases; sleeping at once 10–75% slower ([E18]).
- **Code:** `pthreads/pool.c` (`SPIN_US_DEFAULT`); the variable is set by `scripts/sweep_threads.sh`.

<a id="barriers"></a>
### Barriers

- **What:** a point in the code that every thread must reach before any thread goes on.
- **Why we need them:** when a step uses results that other threads computed in the step before. The quadtree is
  built one level at a time, and the centers of mass are summed from the bottom level up: a level needs the
  centers of mass of the level below, so there is a barrier between levels. The radix sort needs barriers between
  counting, the [prefix sum](#prefix-sum) and moving the keys. In OpenMP and OpenCilk every parallel loop ends with
  one (implicitly, and at `cilk_sync`); our Pthreads pool has its own.
- **Cost:** in our pool a barrier costs 0.32–0.36 μs at 15–16 threads while the threads spin, and 119–225 μs when
  they sleep ([E18]; see [spinning and sleeping](#spin-wait)). The larger cost is that every thread waits for the
  slowest one: on a level with little work, most threads wait. So a level with fewer than 256 quads is done by
  one thread, and the tree build and the centers scale only 1.7–3.4× ([E3]).
- **Code:** `pthreads/pool.c`; the levels in `<version>/tree_adaptive.c`.

<a id="false-sharing"></a>
### False sharing

- **What:** two threads write different variables that sit in the same 64-byte cache line; the line bounces
  between their cores although no data is shared.
- **How we avoid it:** every counter or partial sum written by many threads has its own cache line.
- **Code:** `pthreads/pool.c` (`LINE`), `pthreads/pool.h` (one slot of 8 doubles per thread).

<a id="reduction"></a>
### Reductions

- **What:** many threads compute one result together: a sum, a minimum, a maximum. Updating one shared variable
  would need an atomic operation or a lock for every element. Instead, each thread computes the result of its own
  part, and the $p$ partial results are combined at the end.
- **In our code:**
  - the bounding square of the points: each thread finds the minimum and maximum $x$ and $y$ of its points, and
    the results are combined (OpenMP `reduction(min: …) reduction(max: …)`, a slot per thread in Pthreads);
  - $Z = \sum q_{ij}$, to which every point adds: each thread adds into its own sum (OpenMP
    `reduction(+: zsum)`, an OpenCilk reducer, a slot per thread in Pthreads, on its own cache line, see
    [false sharing](#false-sharing)).
- **Pros:** no synchronization per element. With one thread the order of the additions is the sequential one, so
  $Z$ is bit-identical.
- **Cons:** with many threads $Z$ is added in another order, so it differs in the last digits (~$10^{-14}$,
  [floating-point order](#fp-order)); a minimum or maximum is exact in any order.
- **Code:** `<version>/tree_adaptive.c` (`par_bounding_square`), `openmp/walk.c`, `cilk/sum.h`, `pthreads/walk.c`.

<a id="non-temporal"></a>
### Non-temporal stores

- **What:** a store that bypasses the cache (`movnti`, `_mm_stream_si64`). The processor collects the stores of
  a whole cache line and sends it to memory, without first reading the line in.
- **Pros:** writing a large $P$ normally reads every line first; normal writes reach only 8–10 GB/s on this
  machine at any $p$, non-temporal ones 20–31 GB/s ([E1]). Symmetrization and attraction of `coPapersDBLP` at
  8 threads: 57.6 → 36.6 ms ([E16]).
- **Cons:** slower with 1 thread (the data are not in cache when the next phase reads them), so only the
  parallel versions use them; they need a fence (`_mm_sfence`, ~80 ns) before other threads read the data:
  one per chunk, not per row.
- **Code:** `common/kernels.h`, `<version>/pmatrix.c`.

<a id="fusion"></a>
### Fusion

- **What:** doing two loops over the same data in one pass. Here the symmetrization and the attraction both
  pass over $P$; fused, each nonzero is symmetrized and used for the attraction at once.
- **Pros:** one pass over $P$ instead of two, which matters when the phase is limited by bandwidth.
- **Cons:** the fused loop reads `unif[j]` and $y_j$ at random (24 bytes per node); if they do not fit in L3, it
  loses (+50–70% on a random graph of a million nodes). The rule fuses only when they fit, corrected for the
  graph's [locality](#locality) and for $p$ ([E19]).
- **Code:** `common/kernels.h` (`fuse_pays`), `<version>/pmatrix.c`.

<a id="overlap"></a>
### Overlap of two branches

- **What:** after $\beta$, two branches are independent: A = symmetrization + attraction (limited by memory) and
  R = tree build + centers + walk (limited by arithmetic). They run at the same time on two teams.
- **How:** A gets $k_A$ = round($p$/4) threads, R the rest; when R finishes, its threads help with what is left
  of A. In OpenCilk, A runs as $k_A$ strands that take chunks from a shared counter (`capped_for`).
- **Pros:** the memory-bound branch does not gain from more threads beyond ~4 ([E1]), so the others do the
  walk meanwhile: up to 24% faster at 15 threads ([E4]).
- **Cons:** it pays only when A is large and memory-bound; $\beta$ next to R (both compute-bound) was 9% slower
  ([E20]); OpenMP would need nested regions, which were slower ([E20]).
- **Code:** `pthreads/overlap.c`, `cilk/overlap.c`.

---

## The machine

<a id="smt"></a>
### Hardware threads (SMT)

- **What:** each of the 8 cores runs 2 hardware threads that share its units and caches.
- **Effect:** arithmetic grows 5.2× at 8 threads and 8.4× at 16 ([E1]): the second thread of a core adds about
  60%, not 100%. With all 16 busy, any background task of Windows stops one of our threads and the rest wait
  for it at the next barrier, so 15 threads is the robust choice ([E3]). With more threads than 16
  (oversubscription), threads that spin take the CPU from threads with work.

<a id="memory-hierarchy"></a>
### Memory hierarchy, bandwidth and latency

- **What:** L1 (32 KB per core), L2 (512 KB per core), L3 (16 MB shared), then main memory. *Bandwidth*
  is how many bytes per second a stream of reads delivers; *latency* is how long one random read waits.
- **Effect:** read bandwidth peaks at 37.7 GB/s with 4 threads and falls to 24.3 at 16 ([E1]), so a phase that
  only streams memory (attraction, symmetrization) cannot scale much beyond ~3–4×, whatever the threads.
  Random reads cost far more than a stream: the binary search of the first symmetrization cost 19–39 ns per
  nonzero, against ~2–4 ns for a linear pass ([E23]). So phases with many random reads depend on whether their
  data fit in L2 or L3 ([tiling](#tiling), [fusion](#fusion), [propagation blocking](#propagation-blocking)).

<a id="locality"></a>
### Locality and renumbering

- **What:** how close in memory the data are that are used together. For a graph: how close the indices $i$ and
  $j$ of a nonzero are. The median $|i - j|$ is 70 on `coPapersDBLP`, 11,245 on `k49_norm_10NN` and 96,363 on
  `com-Amazon` ([E8]).
- **Effect:** with small $|i - j|$, consecutive rows read nearby $y_j$, which are already in cache: the
  attraction costs 1.9 ns per nonzero on `coPapersDBLP` and 3.9 on `com-Amazon` ([E3]). Renumbering the nodes of
  `coPapersDBLP` at random made the sequential attraction 1.66× slower ([E3]). The rules for fusion and blocking
  measure locality on a sample of rows.

---

## Measuring

<a id="warm-up"></a>
### Warm-up and timing whole runs

- **Warm-up:** the first computation in a process pays costs that later ones do not. The first write to newly
  allocated memory makes the operating system find and map a page; the threads of OpenMP and OpenCilk start;
  data and code come into the caches. Right after a restart of WSL2, the tree build of `com-Amazon` took 93 ms
  instead of 18 (recorded in `NOTES.md`, "Μετρήσεις που έλεγαν ψέματα"). So every process computes the gradient
  once without timing it, and then times 5 runs ([E3]).
- **Whole runs, not one phase repeated:** a phase timed many times in a row finds its data in the cache, left
  there by its own previous run; in a real run other phases come in between and push them out. The same tree
  build measured 8 ms this way, and 18 ms inside whole runs (same note). So every timed run computes the whole
  gradient, phase after phase, and each phase is timed inside it.
- **Code:** `common/main.c` (option `-t R`).

<a id="ci-median"></a>
### Confidence interval of the median

- **What:** a range that holds the true median with 95% probability, computed from the sorted samples only, with
  no assumption about their distribution (our times are not normal: e.g. two peaks at 16 threads, [E2]).
- **How:** for $n$ sorted samples $x_{(1)} \le \dots \le x_{(n)}$, the true median lies between $x_{(j)}$ and
  $x_{(n+1-j)}$ with probability $1 - 2P(B \le j-1)$, $B \sim \mathrm{Binomial}(n, 1/2)$; take the largest $j$
  with ≥ 95%. For $n$ = 10, from the 2nd to the 9th value; for $n$ = 30, from the 10th to the 21st (Hoefler and
  Belli, SC '15).
- **Our two-stage rule:** 10 samples per point; then, decided once from those 10, as many more as each point
  needs for its interval to be within ±5%: $\min(30, \lceil n\,(h/0.05)^2 \rceil)$ with $h$ the relative half
  width ([E3]).
- **Code:** `scripts/ci.py`, `scripts/need_runs.py`.

<a id="median-mean"></a>
### Median and mean

- **Median:** the time of a typical run; one disturbed process barely moves it.
- **Mean:** what a full t-SNE pays, since it repeats the gradient hundreds of times in one process and a slow
  state can last many iterations ([E26]). The data files give both; the report uses the median and shows the
  mean where they differ.

<a id="fp-order"></a>
### Floating-point order and the last digit

- **What:** floating-point addition is not associative: $(a + b) + c$ can differ from $a + (b + c)$ in the last
  bit (one *ulp*, unit in the last place, ~$2 \cdot 10^{-16}$ relative for doubles).
- **Effect:** with one thread every version adds in the sequential order and agrees bit for bit (same compiler);
  with many threads partial sums are added in another order, and $F^{rep}$, $Z$ differ by ~$10^{-14}$ ([E6]).
  These differences are rounding, not errors.

<a id="compiler-flags"></a>
### Compiler flags

Every version is compiled with the same flags, so that the versions differ only in how they run in parallel
(the compiler is gcc 13.3, and clang 19.1.7 for OpenCilk).

- `-O3`: the highest standard level of optimization. Among other things the compiler inlines small functions,
  unrolls loops, and turns loops into [SIMD](#simd) code when it can prove that this gives the same result.
- `-march=native`: generate code for the processor of the machine that compiles, using all its instructions
  (here AVX2 and FMA). The program may then not run on an older processor.
- `-ffp-contract=fast`: let the compiler fuse a multiplication and an addition into one FMA instruction, which
  is faster and rounds once instead of twice (so the last bit can differ). gcc does it by default with
  `-std=gnu11`, clang only with this flag: without it the walk of clang was 12–15% slower than that of gcc, with
  it ~4% (26.4 → 24.6 ms, gcc 23.5; `NOTES.md`, 26/11).
- `-fopenmp-simd`: obey the `#pragma omp simd` lines ("vectorize this loop") without starting any threads. We use
  it in the loop of the [exact sum](#exact-sum), in every version.
- `-ffast-math`: let the compiler treat floating-point numbers like real numbers: reorder sums, and assume that
  no infinity or NaN appears. This lets it call a vector `exp` (4 values at once) in the [bisection](#bisection):
  62 → 28 ms on `k49_norm_10NN`, with the same $\beta$ (`NOTES.md`, 17/11). We use it **only** in
  `common/bisect.c`: elsewhere the reordering would change results, and under it a test for infinity
  (`isinf`) is not reliable, so `bisect.c` keeps a flag instead. clang also needs `-fveclib=libmvec` to call the
  vector `exp` of glibc.
- `-std=gnu11`: the C11 standard with the GNU extensions.
- `-fopenmp`, `-fopencilk`, `-pthread`: turn on OpenMP, OpenCilk or POSIX threads; each only in its own version.
- `-Wall -Wextra`: more warnings; they do not change the code.
- **Code:** `Makefile`; `make info` prints the compilers and flags in use.
