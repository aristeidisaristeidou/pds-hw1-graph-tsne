/* pmatrix.c (sequential) -- phase 1: P from W. See src/common/tsne.h. */
#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Step 1: every row on its own (beta_i by bisection, then p_{j|i}). */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  for (int64_t i = 0; i < G->n; i++)
    beta[i] = prow_conditional(G, i, u, cond, unif);
}

/* Step 2: symmetrize, in one pass over the nonzeros. cursor[j] starts at
 * the first entry of row j and moves one entry every time a row i meets j;
 * the rows must be visited in increasing order (see prow_symmetrize). */
void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  if (!cursor) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);

  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t i = 0; i < G->n; i++)
    prow_symmetrize(G, i, cond, unif, cursor, scale, P);

  free(cursor);
}
