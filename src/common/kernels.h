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
 * Row i: find beta_i, write p_{j|i} for its entries into cond, and
 * unif[i] = 1/d_i if the row is uniform (0 if not). Returns beta_i.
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
    double p = 1.0 / (double)d;
    for (int64_t k = 0; k < d; k++) c[k] = p;
    unif[i] = p;
    return 0.0;
  }
  return bisect_row(w, d, wmax, log(u), c);
}

/* ---- Phase 1, step 2 ---------------------------------------------------
 * Row i: P[k] = (p_{j|i} + p_{i|j}) * scale, with scale = 1/(2n).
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
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[cursor[j]++];
    P[k] = (cond[k] + pji) * scale;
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
