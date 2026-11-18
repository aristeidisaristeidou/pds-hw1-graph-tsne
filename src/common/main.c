/* main.c -- the driver, the same for every version.
 *
 *   ./build/tsne_<version> data/<graph> [-t reps] [-tree fixed|adaptive]
 *        [-L levels] [-m points] [-D depth] [-theta angle] [-direct] [-o directory]
 *
 * Reads the graph, the given state Y0 and the reference values, computes the
 * gradient, and compares with the reference.
 *
 * Times (-t reps): the whole computation, every phase in its order, runs once
 * to warm up (it allocates and first touches the memory), then `reps` times;
 * for every phase the median and the minimum over the reps are printed.
 * Whole runs, not one phase many times in a row: every phase then finds in
 * the caches what the phase before it left there, as in a real run (the
 * fixed tree's build on com-Amazon: 8 ms one phase in a row, 18 ms in a run).
 * Without -t: one run, no times.
 *
 *   -tree fixed    : grid of 2^L x 2^L leaves; a cell with at most m points
 *                    is summed directly instead of being opened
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

enum { T_COND, T_SYM, T_ATTR, T_BUILD, T_CENTERS, T_WALK, T_GRAD, NPHASE };
static const char *PHASE[NPHASE] = {
  "P: beta and p_j|i", "P: symmetrize", "attraction",
  "tree: build", "tree: centers", "tree: walk", "gradient"};

/* Everything one run needs and produces. */
typedef struct {
  const csr_t *G;
  const double *Y;
  double u, theta;
  int adaptive, L, m, D;
  double *beta, *unif, *cond, *P, *Fattr, *Frep, *grad, Z;
  ftree_t ft;
  atree_t at;
} run_t;

/* The whole computation once; t[phase] = its time in seconds. */
static void run_once(run_t *r, double *t) {
  const csr_t *G = r->G;
  double t0;
  t0 = now(); compute_conditional(G, r->u, r->beta, r->cond, r->unif); t[T_COND] = now() - t0;
  t0 = now(); symmetrize(G, r->cond, r->unif, r->P);                   t[T_SYM] = now() - t0;
  t0 = now(); compute_attraction(G, r->P, r->Y, r->Fattr);             t[T_ATTR] = now() - t0;
  const bhtree_t *B;
  if (r->adaptive) {
    t0 = now(); atree_build(&r->at, r->Y, G->n, r->m, r->D); t[T_BUILD] = now() - t0;
    t0 = now(); atree_centers(&r->at);                       t[T_CENTERS] = now() - t0;
    B = &r->at.bh;
  } else {
    t0 = now(); ftree_build(&r->ft, r->Y, G->n, r->L, r->m); t[T_BUILD] = now() - t0;
    t0 = now(); ftree_centers(&r->ft);                       t[T_CENTERS] = now() - t0;
    B = &r->ft.bh;
  }
  t0 = now(); bh_walk(B, r->theta, r->Frep, &r->Z);                    t[T_WALK] = now() - t0;
  t0 = now(); compute_gradient(G->n, r->Fattr, r->Frep, r->grad);      t[T_GRAD] = now() - t0;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* The median of x[0..k-1] (x is reordered). */
static double median(double *x, int k) {
  qsort(x, (size_t)k, sizeof *x, cmp_double);
  return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]);
}

int main(int argc, char **argv) {
  const char *base = NULL, *tree = "fixed", *outdir = NULL;
  int reps = 0, bad = 0, direct = 0;
  int L = -1, m = -1, D = 16;
  double theta = -1.0;
  for (int a = 1; a < argc; a++) {
    int has_value = a + 1 < argc;
    if      (!strcmp(argv[a], "-t") && has_value)     reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-tree") && has_value)  tree = argv[++a];
    else if (!strcmp(argv[a], "-L") && has_value)     L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-m") && has_value)     m = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-D") && has_value)     D = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-theta") && has_value) theta = atof(argv[++a]);
    else if (!strcmp(argv[a], "-o") && has_value)     outdir = argv[++a];
    else if (!strcmp(argv[a], "-direct"))             direct = 1;
    else if (argv[a][0] != '-' && !base)              base = argv[a];
    else bad = 1;
  }
  int adaptive = !strcmp(tree, "adaptive");
  if (!adaptive && strcmp(tree, "fixed")) bad = 1;
  if (bad || !base || reps < 0 || L == 0 || L > 12 || D < 1 || D > 31) {
    fprintf(stderr, "usage: %s data/<graph> [-t reps] [-tree fixed|adaptive] "
                    "[-L levels (1..12)] [-m points] [-D depth (1..31)] [-theta angle] "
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
  if (theta >= 0.0) S.theta = theta;

  /* Defaults from the sweeps on k49_norm_10NN and com-Amazon: cells of at
   * most 16 points are summed directly, and the grid is the smallest with
   * 4^L >= n/4 (a finer grid does not speed up the walk, and its quads cost
   * 4^L, not n). */
  if (L < 0) { L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < G.n) L++; }
  if (m < 0) m = 16;
  printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g\n", base,
         (long long)G.n, (long long)G.nnz, S.u, S.theta);

  run_t r = { .G = &G, .Y = S.Y0, .u = S.u, .theta = S.theta,
              .adaptive = adaptive, .L = L, .m = m, .D = D };
  r.beta = alloc((size_t)G.n, sizeof(double));
  r.unif = alloc((size_t)G.n, sizeof(double));
  r.cond = alloc((size_t)G.nnz, sizeof(double));
  r.P = alloc((size_t)G.nnz, sizeof(double));
  r.Fattr = alloc(2 * (size_t)G.n, sizeof(double));
  r.Frep = alloc(2 * (size_t)G.n, sizeof(double));
  r.grad = alloc(2 * (size_t)G.n, sizeof(double));

  /* ---- The computation: once, or a warm-up and then reps times ---- */
  double t[NPHASE], *samples = alloc((size_t)(reps > 0 ? reps : 1) * NPHASE, sizeof(double));
  run_once(&r, t);
  for (int k = 0; k < reps; k++) {
    run_once(&r, t);
    for (int ph = 0; ph < NPHASE; ph++) samples[ph * reps + k] = t[ph];
  }

  /* ---- Checks against the reference (results of the last run) ---- */
  int64_t uniform = 0, uniform_ref = 0;
  for (int64_t i = 0; i < G.n; i++) {
    if (r.beta[i] == 0.0) uniform++;
    if (R.beta[i] == 0.0) uniform_ref++;
  }
  double sum, asym;
  check_P(&G, r.P, &sum, &asym);
  printf("phase 1 (P)\n");
  printf("  uniform rows (beta = 0) : %lld (reference: %lld)\n",
         (long long)uniform, (long long)uniform_ref);
  printf("  max |beta - beta_ref|   : %.3e\n", max_abs_diff(r.beta, R.beta, G.n));
  printf("  sum(P) - 1              : %.3e\n", sum - 1.0);
  printf("  max |p_ij - p_ji|       : %.3e\n", asym);
  printf("phase 2 (attraction)\n");
  printf("  max |F - F_ref| / max |F_ref| : %.3e\n", rel_max_err(r.Fattr, R.Fattr, 2 * G.n));

  int64_t nquad = adaptive ? r.at.bh.nquad : r.ft.bh.nquad;
  if (adaptive)
    printf("phases 3-5 (repulsion): adaptive tree, m = %d, D = %d, %lld quads\n",
           m, D, (long long)nquad);
  else
    printf("phases 3-5 (repulsion): fixed tree, L = %d (grid %d x %d), m = %d, %lld quads\n",
           L, 1 << L, 1 << L, m, (long long)nquad);
  double err_F = rel_max_err(r.Frep, R.Frep, 2 * G.n);
  double err_Z = fabs(r.Z - R.Z) / R.Z;
  printf("  max |F - F_ref| / max |F_ref| : %.3e\n", err_F);
  printf("  |Z - Z_ref| / Z_ref           : %.3e\n", err_Z);

  double gmax = 0.0;
  for (int64_t k = 0; k < 2 * G.n; k++) if (fabs(r.grad[k]) > gmax) gmax = fabs(r.grad[k]);
  printf("gradient 4 (F_attr - F_rep)\n");
  printf("  max |g|                       : %.6e\n", gmax);

  /* ---- The exact repulsion, O(n^2), to compare with (only when asked) ---- */
  double t_direct = 1e300;
  if (direct) {
    double *Fdir = alloc(2 * (size_t)G.n, sizeof *Fdir), Zdir = 0.0;
    for (int k = 0; k < (reps < 1 ? 1 : reps < 3 ? reps : 3); k++) {
      double t0 = now();
      compute_repulsion_direct(r.Y, G.n, Fdir, &Zdir);
      double td = now() - t0;
      if (td < t_direct) t_direct = td;
    }
    printf("exact repulsion, O(n^2)\n");
    printf("  exact against the reference   : F %.3e, Z %.3e\n",
           rel_max_err(Fdir, R.Frep, 2 * G.n), fabs(Zdir - R.Z) / R.Z);
    printf("  Barnes-Hut against the exact  : F %.3e, Z %.3e\n",
           rel_max_err(r.Frep, Fdir, 2 * G.n), fabs(r.Z - Zdir) / Zdir);
    free(Fdir);
  }

  if (outdir && save_outputs(outdir, base, G.n, r.beta, r.Fattr, r.Frep, r.Z)) return 1;

  /* ---- Times ---- */
  if (reps > 0) {
    double med[NPHASE], mn[NPHASE];
    for (int ph = 0; ph < NPHASE; ph++) {
      double *x = samples + ph * reps;
      mn[ph] = x[0];
      for (int k = 1; k < reps; k++) if (x[k] < mn[ph]) mn[ph] = x[k];
      med[ph] = median(x, reps);
    }
    printf("times over %d runs after a warm-up (ms)   median       min\n", reps);
    for (int ph = 0; ph < NPHASE; ph++)
      printf("  %-20s              %10.3f %10.3f\n", PHASE[ph], 1e3 * med[ph], 1e3 * mn[ph]);
    if (direct)
      printf("  exact, O(n^2) (min)                           %10.3f   (%.1f times the "
             "tree's build + centers + walk)\n", 1e3 * t_direct,
             t_direct / (med[T_BUILD] + med[T_CENTERS] + med[T_WALK]));
    /* One line for the scripts (medians): see scripts/sweep_trees.sh. */
    printf("csv,%s,%lld,%lld,%s,%d,%d,%d,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4e,%.4e\n",
           base, (long long)G.n, (long long)G.nnz, tree, adaptive ? 0 : L, m, adaptive ? D : 0,
           (long long)nquad, 1e3 * med[T_COND], 1e3 * med[T_SYM], 1e3 * med[T_ATTR],
           1e3 * med[T_BUILD], 1e3 * med[T_CENTERS], 1e3 * med[T_WALK], 1e3 * med[T_GRAD],
           err_F, err_Z);
  }

  if (adaptive) atree_free(&r.at); else ftree_free(&r.ft);
  free(samples); free(r.beta); free(r.unif); free(r.cond); free(r.P);
  free(r.Fattr); free(r.Frep); free(r.grad);
  free(G.idx); free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
