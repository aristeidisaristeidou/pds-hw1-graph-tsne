/* pmatrix.c (sequential) -- phase 1: P from W. See src/common/tsne.h. */
#include "tsne.h"
#include <stdio.h>
#include <stdlib.h>

void compute_P(const graph_t *W, double u, double *beta, double *P) {
  /* cond[k] = p_{j|i}, before symmetrization. Symmetrizing needs the old
   * values of other rows, so it cannot be done in place: two arrays. */
  double *cond = malloc((size_t)W->nnz * sizeof *cond);
  if (!cond) { fprintf(stderr, "compute_P: out of memory\n"); exit(1); }

  /* Step 1: every row on its own (beta_i by bisection, then p_{j|i}). */
  for (int64_t i = 0; i < W->n; i++)
    beta[i] = prow_conditional(W, i, u, cond);

  /* Step 2: symmetrize. Row i reads cond of its neighbors' rows and writes
   * only its own entries of P. */
  int64_t missing = 0;
  for (int64_t i = 0; i < W->n; i++)
    missing += prow_symmetrize(W, i, cond, P);

  free(cond);
  if (missing) {
    fprintf(stderr, "compute_P: %lld entries (i, j) have no (j, i): W is not symmetric\n",
            (long long)missing);
    exit(1);
  }
}
