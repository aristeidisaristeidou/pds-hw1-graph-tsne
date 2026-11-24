/* split.h (OpenMP) -- how a loop over the rows is shared among the threads.
 *
 * Two ways, chosen when the program runs, so that they can be compared
 * without building again:
 *
 *   default         #pragma omp for schedule(runtime): the environment
 *                   variable OMP_SCHEDULE decides, e.g.
 *                     OMP_SCHEDULE=static       equal numbers of rows
 *                     OMP_SCHEDULE=dynamic,64   64 rows at a time, to whoever is free
 *                     OMP_SCHEDULE=guided       big pieces first, then smaller
 *   TSNE_SPLIT=nnz  every thread one block of consecutive rows with about the
 *                   same number of nonzeros (equal rows give 2.2 times the
 *                   average to one thread on coPapersDBLP, degrees 1-3299)
 */
#ifndef SPLIT_H
#define SPLIT_H
#include "tsne.h"
#include <omp.h>
#include <stdlib.h>
#include <string.h>

/* 1 if TSNE_SPLIT=nnz. */
static inline int split_by_nnz(void) {
  const char *s = getenv("TSNE_SPLIT");
  return s && !strcmp(s, "nnz");
}

/* The first row i with ptr[i] >= pos (binary search: ptr only grows). */
static inline int64_t first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* The rows lo .. hi-1 of thread t out of p: about nnz/p nonzeros. */
static inline void nnz_block(const csr_t *G, int t, int p, int64_t *lo, int64_t *hi) {
  *lo = t == 0 ? 0 : first_row_at(G, G->nnz * t / p);
  *hi = t == p - 1 ? G->n : first_row_at(G, G->nnz * (t + 1) / p);
}

#endif
