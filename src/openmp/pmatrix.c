/* pmatrix.c (OpenMP) -- phase 1: P from W. See src/common/tsne.h.
 * The work for one row is in kernels.h; here only how the rows are shared
 * (split.h). */
#include "kernels.h"
#include "split.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Step 1: the rows are independent. With weights, a row costs (bisection
 * steps, 2 to 22) x (degree), so the rows are far from equal. */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  if (split_by_nnz()) {
    #pragma omp parallel
    {
      int64_t lo, hi;
      nnz_block(G, omp_get_thread_num(), omp_get_num_threads(), &lo, &hi);
      for (int64_t i = lo; i < hi; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
    }
  } else {
    #pragma omp parallel for schedule(runtime)
    for (int64_t i = 0; i < G->n; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
  }
}

/* Step 2, two ways (TSNE_SYM chooses; they give the same P):
 *
 *   search  (default)  p_{i|j} of a non-uniform row j by binary search in
 *                      row j. Any row on any thread; no extra memory.
 *   cursors            the sequential method: cursor[j] moves along row j as
 *                      the rows i that meet j come in increasing order. Every
 *                      thread takes one block of rows (equal nonzeros) and
 *                      needs its own cursors, starting at the first entry of
 *                      row j that belongs to its block: n cursors per thread.
 *
 * Without weights every row is uniform and both read only unif: nothing to
 * search and no cursor moves. */
static int64_t *CUR;          /* cursors: threads x n */
static size_t CURcap;

static void symmetrize_cursors(const csr_t *G, const double *cond, const double *unif,
                               double scale, double *P) {
  int64_t n = G->n;
  int p = omp_get_max_threads();
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  }
  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    int64_t lo, hi;
    nnz_block(G, t, p, &lo, &hi);
    /* Set-up: the owner of row j finds, for every block s, the first entry
     * of row j that points into block s (the rows of j are sorted). */
    for (int64_t j = lo; j < hi; j++) {
      if (unif[j] != 0.0) continue;              /* uniform: never searched */
      int s = 0;
      int64_t blo, bhi;
      nnz_block(G, s, p, &blo, &bhi);
      for (int64_t k = G->ptr[j]; k < G->ptr[j + 1]; k++)
        while (s < p && G->idx[k] >= blo) {
          CUR[(size_t)s * n + j] = k;
          if (++s < p) nnz_block(G, s, p, &blo, &bhi);
        }
      while (s < p) CUR[(size_t)s++ * n + j] = G->ptr[j + 1];
    }
    #pragma omp barrier
    int64_t *cursor = CUR + (size_t)t * n;
    for (int64_t i = lo; i < hi; i++)
      prow_symmetrize(G, i, cond, unif, cursor, scale, P);
  }
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  double scale = 1.0 / (2.0 * (double)G->n);
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) {
    symmetrize_cursors(G, cond, unif, scale, P);
  } else if (split_by_nnz()) {
    #pragma omp parallel
    {
      int64_t lo, hi;
      nnz_block(G, omp_get_thread_num(), omp_get_num_threads(), &lo, &hi);
      for (int64_t i = lo; i < hi; i++) prow_symmetrize_search(G, i, cond, unif, scale, P);
    }
  } else {
    #pragma omp parallel for schedule(runtime)
    for (int64_t i = 0; i < G->n; i++) prow_symmetrize_search(G, i, cond, unif, scale, P);
  }
}
