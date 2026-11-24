/* kernels.h -- the work for ONE row, the same in every version.
 *
 * static inline: the compiler puts the body inside the loop of the version
 * that calls it. As separate functions in another file they cost 6-18% of
 * the attraction (measured), because rows are short.
 */
#ifndef KERNELS_H
#define KERNELS_H
#include "tsne.h"
#include <math.h>

/* ---- Phase 1, step 1 ---------------------------------------------------
 * Row i: find beta_i. A uniform row writes only unif[i] = 1/d_i: its p_{j|i}
 * are all that number, and writing it d_i times into cond (and reading it
 * back in step 2) is memory traffic for nothing (com-Amazon, where every row
 * is uniform: P 9.0 -> 6.1 ms). Any other row writes its p_{j|i} into cond
 * and unif[i] = 0. Returns beta_i (0 for a uniform row).
 * Reads and writes only what belongs to row i.                             */
static inline double prow_conditional(const csr_t *G, int64_t i, double u,
                                      double *cond, double *unif) {
  int64_t start = G->ptr[i];
  int64_t d = G->ptr[i + 1] - start;          /* the degree of node i */
  const double *w = G->val + start;           /* the weights of row i */
  double *c = cond + start;                   /* where its p_{j|i} go */
  unif[i] = 0.0;
  if (d == 0) return 0.0;

  /* Uniform row: the target perplexity is min(u, d) = d, or the weights
   * are all equal and beta changes nothing. No bisection. */
  double wmax = w[0], wmin = w[0];
  int uniform = (double)d <= u;
  if (!uniform) {
    for (int64_t k = 1; k < d; k++) {
      if (w[k] > wmax) wmax = w[k];
      if (w[k] < wmin) wmin = w[k];
    }
    uniform = (wmax == wmin);
  }
  if (uniform) {
    unif[i] = 1.0 / (double)d;          /* cond of this row is left as it is */
    return 0.0;
  }
  return bisect_row(w, d, wmax, log(u), c);
}

/* ---- Phase 1, step 2 ---------------------------------------------------
 * Row i: P[k] = (p_{j|i} + p_{i|j}) * scale, with scale = 1/(2n).
 *
 * p_{j|i} is unif[i] if row i is uniform (cond holds nothing for it), else
 * cond[k].
 *
 * p_{i|j} lives in row j. If row j is uniform it is 1/d_j = unif[j]: no
 * search. Otherwise it is cond[] at the position of i inside row j, and
 * cursor[j] is that position, PROVIDED the rows i that share a cursor are
 * visited in increasing order: row j lists its neighbors in increasing
 * order, so the first i that meets j is its first entry, the next i its
 * second, and so on.
 * Writes only the entries of row i in P, and moves cursor[j].              */
static inline void prow_symmetrize(const csr_t *G, int64_t i, const double *cond,
                                   const double *unif, int64_t *cursor,
                                   double scale, double *P) {
  double pi = unif[i];
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[cursor[j]++];
    P[k] = (pij + pji) * scale;
  }
}

/* The position of i in row j (it is there: W is symmetric). Binary search,
 * the indices of a row are sorted.                                         */
static inline int64_t find_in_row(const csr_t *G, int64_t j, int64_t i) {
  int64_t lo = G->ptr[j], hi = G->ptr[j + 1] - 1;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->idx[mid] < i) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Row i, as prow_symmetrize, but p_{i|j} of a non-uniform row j is found by
 * binary search in row j instead of a cursor: no order between the rows, so
 * any thread can take any row. O(log d_j) per entry instead of O(1).
 * Writes only the entries of row i in P.                                   */
static inline void prow_symmetrize_search(const csr_t *G, int64_t i, const double *cond,
                                          const double *unif, double scale, double *P) {
  double pi = unif[i];
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    P[k] = (pij + pji) * scale;
  }
}

/* ---- Phase 2 -----------------------------------------------------------
 * Row i: F_i = sum over the neighbors j of i of
 *              p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j)
 * P[k] and idx[k] are read in order; Y[2*j], Y[2*j+1] is a jump in memory
 * for every neighbor. Writes only F[2*i], F[2*i+1].                        */
static inline void attraction_row(const csr_t *G, const double *P, const double *Y,
                                  int64_t i, double *F) {
  double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double dx = xi - Y[2 * j];
    double dy = yi - Y[2 * j + 1];
    double a = P[k] / (1.0 + dx * dx + dy * dy);   /* the entry a_ij of A */
    fx += a * dx;
    fy += a * dy;
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

#endif
