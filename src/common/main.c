/* main.c -- the driver, the same for every version.
 *
 *   ./build/tsne_<version> data/<graph> [-t reps]
 *
 * Reads the graph, the given state Y0 and the reference values, runs the
 * phases, and compares with the reference. With -t, every phase is run
 * `reps` times and the best time is printed; without it, no times.
 */
#include "tsne.h"
#include "data.h"
#include <limits.h>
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
  const char *base = NULL;
  int reps = 1, show_times = 0;
  for (int a = 1; a < argc; a++) {
    if (strcmp(argv[a], "-t") == 0 && a + 1 < argc) { show_times = 1; reps = atoi(argv[++a]); }
    else if (argv[a][0] != '-' && !base) base = argv[a];
    else base = NULL, a = argc;
  }
  if (!base || reps < 1) { fprintf(stderr, "usage: %s data/<graph> [-t reps]\n", argv[0]); return 1; }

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

  if (show_times) {
    printf("times, best of %d (ms)\n", reps);
    printf("  P: beta and p_j|i : %10.3f\n", 1e3 * t_cond);
    printf("  P: symmetrize     : %10.3f\n", 1e3 * t_sym);
    printf("  P: total          : %10.3f\n", 1e3 * (t_cond + t_sym));
    printf("  attraction        : %10.3f\n", 1e3 * t_attr);
  }

  free(beta); free(unif); free(cond); free(P); free(Fattr);
  free(G.idx); free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
