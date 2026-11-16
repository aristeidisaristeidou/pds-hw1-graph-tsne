/* prow.c -- phase 1 (P from W), the work for one row. See tsne.h. */
#include "tsne.h"
#include <math.h>

#define H_TOL     1e-5   /* stop when |H - target| < H_TOL (from the statement) */
#define MAX_STEPS 100    /* ... or after this many steps                        */

/* Entropy of a row at a given beta.
 *
 * lr[k] = log(w_k / w_max) <= 0, so  w_k^beta  is proportional to
 * e_k = exp(beta * lr[k]), which cannot overflow. With S = sum e_k and
 * p_k = e_k / S:
 *
 *   H = -sum p_k log p_k = -sum p_k (beta lr[k] - log S)
 *     = log S - beta * (sum e_k lr[k]) / S
 */
static double entropy(const double *lr, int64_t d, double beta) {
  double S = 0.0, T = 0.0;
  for (int64_t k = 0; k < d; k++) {
    double e = exp(beta * lr[k]);
    S += e;
    T += e * lr[k];
  }
  return log(S) - beta * T / S;
}

double prow_conditional(const graph_t *W, int64_t i, double u, double *cond) {
  int64_t start = W->colptr[i];
  int64_t d = W->colptr[i + 1] - start;      /* the degree of node i */
  if (d == 0) return 0.0;
  const double *w = W->val + start;          /* the weights of row i */
  double *c = cond + start;                  /* where its p_{j|i} go */

  double wmax = w[0], wmin = w[0];
  for (int64_t k = 1; k < d; k++) {
    if (w[k] > wmax) wmax = w[k];
    if (w[k] < wmin) wmin = w[k];
  }

  /* Uniform row: the target perplexity is min(u, d) = d, or the weights are
   * all equal and beta changes nothing. No bisection. */
  if ((double)d <= u || wmax == wmin) {
    for (int64_t k = 0; k < d; k++) c[k] = 1.0 / (double)d;
    return 0.0;
  }

  /* Keep the log ratios in the row's own entries of cond; they are replaced
   * by the probabilities at the end. */
  for (int64_t k = 0; k < d; k++) c[k] = log(w[k] / wmax);

  /* The entropy decreases as beta grows: log d at beta = 0, and we want
   * log u < log d. While no beta with H below the target has been seen
   * (hi is infinite), double beta; after that, bisect [lo, hi]. */
  double target = log(u);
  double lo = 0.0, hi = INFINITY, beta = 1.0;
  for (int step = 0; step < MAX_STEPS; step++) {
    double H = entropy(c, d, beta);
    if (fabs(H - target) < H_TOL) break;
    if (H > target) {                        /* too flat: beta must grow   */
      lo = beta;
      beta = isinf(hi) ? 2.0 * beta : 0.5 * (lo + hi);
    } else {                                 /* too sharp: beta must shrink */
      hi = beta;
      beta = 0.5 * (lo + hi);
    }
  }

  double S = 0.0;
  for (int64_t k = 0; k < d; k++) {
    c[k] = exp(beta * c[k]);
    S += c[k];
  }
  for (int64_t k = 0; k < d; k++) c[k] /= S;
  return beta;
}

int64_t find_entry(const graph_t *W, int64_t j, int64_t i) {
  int64_t lo = W->colptr[j], hi = W->colptr[j + 1] - 1;
  while (lo <= hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (W->row[mid] == i) return mid;
    if (W->row[mid] < i) lo = mid + 1;
    else                 hi = mid - 1;
  }
  return -1;
}

int64_t prow_symmetrize(const graph_t *W, int64_t i, const double *cond, double *P) {
  double scale = 1.0 / (2.0 * (double)W->n);
  int64_t missing = 0;
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
    int64_t j = W->row[k];                   /* cond[k]  is p_{j|i} */
    int64_t kt = find_entry(W, j, i);        /* cond[kt] is p_{i|j} */
    if (kt < 0) { missing++; P[k] = 0.0; continue; }
    P[k] = (cond[k] + cond[kt]) * scale;
  }
  return missing;
}
