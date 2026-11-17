/* main.c -- the driver, the same for every version.
 *
 *   ./build/tsne_<version> data/<graph>
 *
 * Reads the graph, the given state Y0 and the reference values, runs the
 * phases, and compares with the reference.
 */
#include "tsne.h"
#include <stdio.h>
#include <stdlib.h>

static void *alloc(size_t count, size_t size) {
  void *p = malloc(count * size);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

int main(int argc, char **argv) {
  if (argc != 2) { fprintf(stderr, "usage: %s data/<graph>\n", argv[0]); return 1; }

  graph_t W; state_t S; ref_t R;
  if (read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;
  if (S.n != W.n || R.n != W.n) { fprintf(stderr, "sizes do not match\n"); return 1; }
  check_graph(&W);
  printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g\n", argv[1],
         (long long)W.n, (long long)W.nnz, S.u, S.theta);

  /* ---- Phase 1: P from W ---- */
  double *beta = alloc((size_t)W.n, sizeof *beta);
  double *P = alloc((size_t)W.nnz, sizeof *P);
  compute_P(&W, S.u, beta, P);

  int64_t uniform = 0, uniform_ref = 0;
  for (int64_t i = 0; i < W.n; i++) {
    if (beta[i] == 0.0) uniform++;
    if (R.beta[i] == 0.0) uniform_ref++;
  }
  double sum, asym;
  check_P(&W, P, &sum, &asym);
  printf("phase 1 (P)\n");
  printf("  uniform rows (beta = 0) : %lld (reference: %lld)\n",
         (long long)uniform, (long long)uniform_ref);
  printf("  max |beta - beta_ref|   : %.3e\n", max_abs_diff(beta, R.beta, W.n));
  printf("  sum(P) - 1              : %.3e\n", sum - 1.0);
  printf("  max |p_ij - p_ji|       : %.3e\n", asym);

  /* ---- Phase 2: the attraction ---- */
  double *Fattr = alloc(2 * (size_t)W.n, sizeof *Fattr);
  compute_attraction(&W, P, S.Y0, Fattr);
  printf("phase 2 (attraction)\n");
  printf("  max |F - F_ref| / max |F_ref| : %.3e\n", rel_max_err(Fattr, R.Fattr, 2 * W.n));

  free(beta); free(P); free(Fattr);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
