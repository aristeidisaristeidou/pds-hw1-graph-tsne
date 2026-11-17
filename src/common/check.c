/* check.c -- checks of the input and of the results, and the clock.
 * Sequential on purpose: none of this is part of the timed computation. */
#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* A copy of ptr[0..n-1]: cursor[j] walks along row j (see prow_symmetrize). */
static int64_t *new_cursors(const csr_t *G) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  if (!cursor) { fprintf(stderr, "out of memory\n"); exit(1); }
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);
  return cursor;
}

static void bad_graph(const char *problem, int64_t i, int64_t k) {
  fprintf(stderr, "check_graph: %s at row %lld, entry %lld\n",
          problem, (long long)i, (long long)k);
  exit(1);
}

void check_graph(const csr_t *G) {
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      if (j < 0 || j >= G->n)                      bad_graph("index out of range", i, k);
      if (j == i)                                  bad_graph("diagonal entry", i, k);
      if (k > G->ptr[i] && G->idx[k - 1] >= j)     bad_graph("indices not sorted", i, k);
      if (!(G->val[k] > 0.0))                      bad_graph("weight not positive", i, k);
    }
  }
  /* Symmetric: visiting the rows in order, the entry (i, j) must find the
   * entry (j, i) under the cursor of row j, with the same weight. */
  int64_t *cursor = new_cursors(G);
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      int64_t kt = cursor[j]++;
      if (kt >= G->ptr[j + 1] || G->idx[kt] != i || G->val[kt] != G->val[k])
        bad_graph("not symmetric", i, k);
    }
  }
  free(cursor);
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

void check_P(const csr_t *G, const double *P, double *sum, double *asym) {
  double s = 0.0, a = 0.0;
  int64_t *cursor = new_cursors(G);
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      s += P[k];
      int64_t kt = cursor[G->idx[k]]++;       /* the entry (j, i) */
      double e = fabs(P[k] - P[kt]);
      if (e > a) a = e;
    }
  }
  free(cursor);
  *sum = s;
  *asym = a;
}
