/* check.c -- checks of the input and of the results. See tsne.h.
 * Sequential on purpose: this is not part of the timed computation. */
#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void check_graph(const graph_t *W) {
  for (int64_t i = 0; i < W->n; i++) {
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
      int64_t j = W->row[k];
      const char *problem = NULL;
      if (j < 0 || j >= W->n)                         problem = "index out of range";
      else if (j == i)                                problem = "diagonal entry";
      else if (k > W->colptr[i] && W->row[k - 1] >= j) problem = "indices not sorted";
      else if (!(W->val[k] > 0.0))                    problem = "weight not positive";
      if (problem) {
        fprintf(stderr, "check_graph: %s at row %lld, entry %lld\n",
                problem, (long long)i, (long long)k);
        exit(1);
      }
    }
  }
}

double max_abs_diff(const double *a, const double *b, int64_t len) {
  double m = 0.0;
  for (int64_t k = 0; k < len; k++) {
    double e = fabs(a[k] - b[k]);
    if (e > m) m = e;
  }
  return m;
}

double rel_max_err(const double *x, const double *ref, int64_t len) {
  double m = 0.0;
  for (int64_t k = 0; k < len; k++)
    if (fabs(ref[k]) > m) m = fabs(ref[k]);
  return max_abs_diff(x, ref, len) / m;
}

void check_P(const graph_t *W, const double *P, double *sum, double *asym) {
  double s = 0.0, a = 0.0;
  for (int64_t i = 0; i < W->n; i++) {
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
      s += P[k];
      int64_t kt = find_entry(W, W->row[k], i);
      double e = kt < 0 ? fabs(P[k]) : fabs(P[k] - P[kt]);
      if (e > a) a = e;
    }
  }
  *sum = s;
  *asym = a;
}
