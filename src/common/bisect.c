/* bisect.c -- phase 1: beta of one non-uniform row, by bisection.
 *
 * This file alone is compiled with -ffast-math (see the Makefile): it lets
 * the compiler compute exp and log for 4 entries at a time (AVX2). That
 * makes the bisection 2.2 times faster on k49_norm_10NN, with the same beta.
 * With -ffast-math there is no infinity to test for, hence the flag
 * `bracketed` below.
 */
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

double bisect_row(const double *w, int64_t d, double wmax, double target, double *c) {
  /* Keep the log ratios in c; they are replaced by the probabilities at
   * the end. */
  for (int64_t k = 0; k < d; k++) c[k] = log(w[k] / wmax);

  /* The entropy decreases as beta grows: log d at beta = 0, and the target
   * is below that. Until a beta with H below the target has been seen
   * (bracketed), double beta; after that, bisect [lo, hi]. */
  double lo = 0.0, hi = 0.0, beta = 1.0;
  int bracketed = 0;
  for (int step = 0; step < MAX_STEPS; step++) {
    double H = entropy(c, d, beta);
    if (fabs(H - target) < H_TOL) break;
    if (H > target) {                        /* too flat: beta must grow    */
      lo = beta;
      beta = bracketed ? 0.5 * (lo + hi) : 2.0 * beta;
    } else {                                 /* too sharp: beta must shrink */
      hi = beta;
      bracketed = 1;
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
