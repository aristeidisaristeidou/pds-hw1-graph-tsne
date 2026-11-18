/* direct.c (sequential) -- the exact repulsion, O(n^2). See src/common/tsne.h. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  /* The coordinates in two arrays: see direct_point in bh.h. */
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  if (!x || !y) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  /* Every point on its own: it reads x, y and writes only its own force. */
  double zsum = 0.0;
  for (int64_t i = 0; i < n; i++) {
    bh_sum_t s = direct_point(x[i], y[i], x, y, n);
    Frep[2 * i] = s.fx;
    Frep[2 * i + 1] = s.fy;
    zsum += s.z;
  }
  for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= zsum;
  *Z = zsum;
  free(x); free(y);
}
