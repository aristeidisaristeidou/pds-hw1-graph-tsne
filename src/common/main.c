/* main.c -- the driver, the same for every version.
 *
 *   ./build/tsne_<version> data/<graph> [-t reps]
 *                          [-tree fixed|adaptive] [-L levels] [-m points] [-D depth]
 *                          [-theta angle]
 *
 * Reads the graph, the given state Y0 and the reference values, runs the
 * phases, and compares with the reference. With -t, every phase is run
 * `reps` times and the best time is printed; without it, no times.
 *
 *   -tree fixed    : grid of 2^L x 2^L leaves; a cell with at most m points
 *                    is summed directly (m = 0: always down to the leaves)
 *   -tree adaptive : leaves of at most m points, at most D levels
 *   -theta         : instead of the theta of the data (0: the exact sum)
 *   -direct        : also the exact repulsion, O(n^2), and how far Barnes-Hut
 *                    is from it
 *   -o directory   : save beta, Fattr, Frep (raw doubles) and Z (text) there
 */
#include "tsne.h"
#include "data.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *alloc(size_t count, size_t size) {
  void *p = malloc(count * size);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

/* Run `code` reps times; best = the shortest time, in seconds. The first
 * run also pays for the first touch of freshly allocated memory. */
#define TIMED(best, code)                                     \
  do {                                                        \
    best = 1e300;                                             \
    for (int rep_ = 0; rep_ < reps; rep_++) {                 \
      double t0_ = now();                                     \
      code;                                                   \
      double t_ = now() - t0_;                                \
      if (t_ < best) best = t_;                               \
    }                                                         \
  } while (0)

int main(int argc, char **argv) {
  const char *base = NULL, *tree = "fixed", *outdir = NULL;
  int reps = 1, show_times = 0, bad = 0, direct = 0;
  int L = -1, m = -1, D = 16;
  double theta = -1.0;
  for (int a = 1; a < argc; a++) {
    int has_value = a + 1 < argc;
    if      (!strcmp(argv[a], "-t") && has_value)    { show_times = 1; reps = atoi(argv[++a]); }
    else if (!strcmp(argv[a], "-tree") && has_value) tree = argv[++a];
    else if (!strcmp(argv[a], "-L") && has_value)    L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-m") && has_value)    m = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-D") && has_value)    D = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-theta") && has_value) theta = atof(argv[++a]);
    else if (!strcmp(argv[a], "-o") && has_value)    outdir = argv[++a];
    else if (!strcmp(argv[a], "-direct"))            direct = 1;
    else if (argv[a][0] != '-' && !base)             base = argv[a];
    else bad = 1;
  }
  int adaptive = !strcmp(tree, "adaptive");
  if (!adaptive && strcmp(tree, "fixed")) bad = 1;
  if (bad || !base || reps < 1 || L > 12 || D < 1 || D > 31) {
    fprintf(stderr, "usage: %s data/<graph> [-t reps] [-tree fixed|adaptive] "
                    "[-L levels (<= 12)] [-m points] [-D depth (<= 31)] [-theta angle] "
                    "[-direct] [-o directory]\n", argv[0]);
    return 1;
  }

  /* ---- Read (not timed) ---- */
  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R)) return 1;
  if (S.n != W.n || R.n != W.n) { fprintf(stderr, "sizes do not match\n"); return 1; }
  if (W.n > INT32_MAX) { fprintf(stderr, "too many nodes for 32-bit indices\n"); return 1; }

  /* Our own form of the graph: the same arrays, with 32-bit indices. */
  csr_t G = { W.n, W.nnz, W.colptr, alloc((size_t)W.nnz, sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row); W.row = NULL;
  check_graph(&G);
  const double *Y = S.Y0;
  if (theta >= 0.0) S.theta = theta;
  printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g\n", base,
         (long long)G.n, (long long)G.nnz, S.u, S.theta);

  /* ---- Phase 1: P from W ---- */
  double *beta = alloc((size_t)G.n, sizeof *beta);
  double *unif = alloc((size_t)G.n, sizeof *unif);
  double *cond = alloc((size_t)G.nnz, sizeof *cond);
  double *P = alloc((size_t)G.nnz, sizeof *P);
  double t_cond, t_sym;
  TIMED(t_cond, compute_conditional(&G, S.u, beta, cond, unif));
  TIMED(t_sym, symmetrize(&G, cond, unif, P));

  int64_t uniform = 0, uniform_ref = 0;
  for (int64_t i = 0; i < G.n; i++) {
    if (beta[i] == 0.0) uniform++;
    if (R.beta[i] == 0.0) uniform_ref++;
  }
  double sum, asym;
  check_P(&G, P, &sum, &asym);
  printf("phase 1 (P)\n");
  printf("  uniform rows (beta = 0) : %lld (reference: %lld)\n",
         (long long)uniform, (long long)uniform_ref);
  printf("  max |beta - beta_ref|   : %.3e\n", max_abs_diff(beta, R.beta, G.n));
  printf("  sum(P) - 1              : %.3e\n", sum - 1.0);
  printf("  max |p_ij - p_ji|       : %.3e\n", asym);

  /* ---- Phase 2: the attraction ---- */
  double *Fattr = alloc(2 * (size_t)G.n, sizeof *Fattr);
  double t_attr;
  TIMED(t_attr, compute_attraction(&G, P, Y, Fattr));
  printf("phase 2 (attraction)\n");
  printf("  max |F - F_ref| / max |F_ref| : %.3e\n", rel_max_err(Fattr, R.Fattr, 2 * G.n));

  /* ---- Phases 3-5: the repulsion ---- */
  /* Defaults from the sweeps on k49_norm_10NN and com-Amazon
   * (results/timings/trees_seq_*.csv): cells of at most 16 points are summed
   * directly, and the grid is the smallest with 4^L >= n/4. A finer grid does
   * not speed up the walk, and its build and centers cost 4^L, not n. */
  if (L < 0) { L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < G.n) L++; }
  if (m < 0) m = 16;
  double *Frep = alloc(2 * (size_t)G.n, sizeof *Frep);
  double Z = 0.0, t_build, t_centers, t_walk;
  int64_t cells;
  if (adaptive) {
    atree_t T = {0};
    TIMED(t_build, atree_build(&T, Y, G.n, m, D));
    TIMED(t_centers, atree_centers(&T));
    TIMED(t_walk, atree_walk(&T, S.theta, Frep, &Z));
    cells = T.nnode;
    printf("phases 3-5 (repulsion): adaptive tree, m = %d, D = %d, %lld cells\n",
           m, D, (long long)cells);
    atree_free(&T);
  } else {
    ftree_t T = {0};
    TIMED(t_build, ftree_build(&T, Y, G.n, L));
    TIMED(t_centers, ftree_centers(&T));
    TIMED(t_walk, ftree_walk(&T, S.theta, m, Frep, &Z));
    cells = T.ncell;
    printf("phases 3-5 (repulsion): fixed tree, L = %d (grid %d x %d), m = %d, %lld cells\n",
           L, 1 << L, 1 << L, m, (long long)cells);
    ftree_free(&T);
  }
  double err_F = rel_max_err(Frep, R.Frep, 2 * G.n);
  double err_Z = fabs(Z - R.Z) / R.Z;
  printf("  max |F - F_ref| / max |F_ref| : %.3e\n", err_F);
  printf("  |Z - Z_ref| / Z_ref           : %.3e\n", err_Z);

  /* ---- Step 4: the gradient ---- */
  double *grad = alloc(2 * (size_t)G.n, sizeof *grad);
  double t_grad;
  TIMED(t_grad, compute_gradient(G.n, Fattr, Frep, grad));
  double gmax = 0.0;
  for (int64_t k = 0; k < 2 * G.n; k++) if (fabs(grad[k]) > gmax) gmax = fabs(grad[k]);
  printf("gradient 4 (F_attr - F_rep)\n");
  printf("  max |g|                       : %.6e\n", gmax);

  /* ---- The exact repulsion, O(n^2), to compare with (only when asked) ---- */
  double t_direct = 0.0;
  if (direct) {
    double *Fdir = alloc(2 * (size_t)G.n, sizeof *Fdir);
    double Zdir = 0.0;
    int reps_all = reps;
    if (reps > 3) reps = 3;                 /* it is slow: at most 3 runs */
    TIMED(t_direct, compute_repulsion_direct(Y, G.n, Fdir, &Zdir));
    reps = reps_all;
    printf("exact repulsion, O(n^2)\n");
    printf("  exact against the reference   : F %.3e, Z %.3e\n",
           rel_max_err(Fdir, R.Frep, 2 * G.n), fabs(Zdir - R.Z) / R.Z);
    printf("  Barnes-Hut against the exact  : F %.3e, Z %.3e\n",
           rel_max_err(Frep, Fdir, 2 * G.n), fabs(Z - Zdir) / Zdir);
    free(Fdir);
  }

  if (outdir && save_outputs(outdir, base, G.n, beta, Fattr, Frep, Z)) return 1;

  if (show_times) {
    printf("times, best of %d (ms)\n", reps);
    printf("  P: beta and p_j|i : %10.3f\n", 1e3 * t_cond);
    printf("  P: symmetrize     : %10.3f\n", 1e3 * t_sym);
    printf("  P: total          : %10.3f\n", 1e3 * (t_cond + t_sym));
    printf("  attraction        : %10.3f\n", 1e3 * t_attr);
    printf("  tree: build       : %10.3f\n", 1e3 * t_build);
    printf("  tree: centers     : %10.3f\n", 1e3 * t_centers);
    printf("  tree: walk        : %10.3f\n", 1e3 * t_walk);
    printf("  gradient          : %10.3f\n", 1e3 * t_grad);
    if (direct)
      printf("  exact, O(n^2)     : %10.3f   (%.1f times the tree's build + centers + walk)\n",
             1e3 * t_direct, t_direct / (t_build + t_centers + t_walk));
    /* One line for the scripts: see scripts/sweep_trees.sh for the columns. */
    printf("csv,%s,%lld,%lld,%s,%d,%d,%d,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4e,%.4e\n",
           base, (long long)G.n, (long long)G.nnz, tree, adaptive ? 0 : L, m, adaptive ? D : 0,
           (long long)cells, 1e3 * t_cond, 1e3 * t_sym, 1e3 * t_attr,
           1e3 * t_build, 1e3 * t_centers, 1e3 * t_walk, err_F, err_Z);
  }

  free(beta); free(unif); free(cond); free(P); free(Fattr); free(Frep); free(grad);
  free(G.idx); free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
