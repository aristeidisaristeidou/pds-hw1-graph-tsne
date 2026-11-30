# Prototypes

Throwaway programs used to measure alternatives before choosing one, with the
results they printed. They were written outside the repository, in a folder
`../prototypes` next to it, and were copied here unchanged on 2026-11-29 so that
every number the report takes from them has its source in the repository
(see `EXPERIMENTS.md`). They are not built by the `Makefile`. One change since: `sym_rule_eval.py` skips
a rule that has no data in the file it reads (it stopped with an error on
`sym_rule_2026-11-25.txt`, which has no per-row rule).

Each one links code of the repository and is built against a specific commit
of it (the table below); to rebuild one, check that commit out first. The build
lines at the top of each file assume the old location: from the root of the
repository, write `prototypes/` where they write `../prototypes/`.

| File | Built against | What it measured |
|---|---|---|
| `walk4.c` | `ada358c` | quads walk on the fixed tree (first version) |
| `walk_quads.c` | `ada358c` | quads walk on both trees, 1-16 threads |
| `sym_parallel.c`, `proto_common.h` | `642f9be` | three parallel symmetrizations |
| `direct_parallel.c`, `proto_common.h` | `642f9be` | exact O(n^2), gather vs each pair once, 1-16 threads |
| `par_trees.c` | `5b26876` | parallel build + centers of both trees (3 ways for the fixed one), and the whole repulsion, 1-16 threads |
| `p_phase.c` | `5ce67ef` | phase 1: bisection steps per row; uniform rows without writing p_{j\|i} |
| `attr_variants.c` | `0caa9af` | phase 2: x[]/y[] apart, (D-A)Y^T in two passes, graph renumbered in Morton order |
| `clustered.c` | `ac447fb` | both trees when part of the points is crowded into a blob |
| `par_hybrid.c` (includes `par_trees.c`) | `1d20b1e` | hybrid quadtree (dense top grid + adaptive refinement) vs F-radix, F-atom, A-omp, 1-16 threads, with and without a crowded blob |
| `walk_stats.c` | `8cc95a6` | interactions per point in the walk; median distance of neighbours in the numbering |
| `sym_nt.c` | working tree of 2026-11-24 (after `4042967`) | symmetrize with non-temporal stores for P, and the attraction after it, 1-16 threads |
| `sym_search.c` | `2811f52` | seven ways to find p_{i|j} in the parallel symmetrization, also with random weights (`-w`) |
| `sym_search2.c` | `2811f52` | compact cursors and non-temporal stores (sfence per thread), with the attraction after them |
| `sym_rule.c`, `sym_rule_eval.py`, `sym_rule_2026-11-25.txt` | `af03ac2` | where cursors and binary search cross over, ten weighted graphs x seven p; score of every selection rule |
| `sym_rule.c` (variant R), `sym_rule_perrow_2026-11-26.txt` | `af03ac2` headers | per-row choice (cursor only for rows of degree >= 2p): rejected, 24.5% from the best on average |
| `tree_omp_prof.c` | `3cd9210` | OpenMP tree build by stage, static vs dynamic loops, radix blocks = 1 or 4 x threads, 8 and 16 threads (alone, without the other phases) |
| `grain_bench.c`, `grain_rule_2026-11-26.txt` | working tree after `3dcd790` (TSNE_GRAIN=rule) | the repository's OpenMP and Cilk row phases and walk on real and synthetic graphs (1M nodes, degree 2-32), TSNE_GRAIN = 64 / rule / 16 / 256 |
| `tree_bench.c`, `tree_blocks_cilk_2026-11-26.txt` | `30f2a91` | Cilk tree build + centers with radix blocks = 1/2/4/8 x workers, n = 38k to 3M, 8/15/16 workers (cold caches) |
| `compare_2026-11-26.json` | working tree before `30f2a91` (grain rule default) | seq gcc, seq clang, OpenMP and Cilk at 1/8/15/16 threads, per phase, 3 rounds, performance mode |
| `overlap.c`, `overlap_interference.sh`, `count_threads.c`, `overlap_2026-11-26.txt` | `1f0b908` (code = `bdac041`), repository objects without `main.o` | the two independent branches (P + attraction, tree + walk) at the same time: OpenMP nested teams, Cilk `cilk_spawn`, hardware interference with two processes, thread creations of libgomp |
| `fuse.c`, `fuse_sweep.sh`, `fuse_summary.py`, `fuse_2026-11-26.csv` | `85b4d4a` (code = `bdac041`), repository objects without `main.o` | symmetrization and attraction in one pass (fused row kernel), OpenMP and Cilk, 3 graphs, p = 1-16, 7 rounds |
| `direct_tiled.c`, `direct_tiled_2026-11-27.csv` | `6c13808`, repository objects without `main.o` | the exact O(n^2) repulsion with tiling (blocks of 64 rows x pieces of C = 256-2048 points), OpenMP, k49, p = 1-16: C = 256 equal at p = 1-2, -42 to -45% at p = 8-16; moved into the repository on 27/11 (`direct_pairs_block` in `src/common/bh.h`, C = L1/128, all versions; measured with `scripts/sweep_direct_tile.sh`) |
| `symblock.c`, `symblock_2026-11-27.{csv,txt}` | `d660549`, OpenMP objects without `main.o` | symmetrize with propagation blocking (count, scatter by destination-row bin, place per bin) vs the current one; 9 graphs, p = 1-15, B = 16-4096: synth1M_w 0.40-0.46 of the current at p >= 4 (336 -> 133 ms at 15), synthF_200k_d64_w 0.41-0.63; loses on graphs that fit in L3 or have locality (k49, 50k, synthC5h, all unweighted: x1.1-3.3); P bit-identical |
| `symblock_rule.py`, `symblock_rule_2026-11-27.txt`, `symblock_oos_2026-11-27.csv` | from the .mat files; `symblock.c` | the proposed blocking rule (8 nnz_nu (1 - lambda_nu) > L3, lambda_nu = locality over entries with a non-uniform column) and fuse_pays for 15 graphs: matches every prototype measurement except synthF_200k_d16_w at p = 1 (+5%); lambda_nu is needed (synthC5h: lambda = 0.60 would say yes and lose); fuse_pays says no wherever blocking is chosen. Out of sample: synthF_200k_d32_w (yes) 0.40-0.94 of the current, synthC1h (no) blocking would lose x1.2-2.5, synthF_200k_d8_w (no) would lose at p = 1/8/15, gain at 4; bins from 32 nnz / L2 within noise of the best |
