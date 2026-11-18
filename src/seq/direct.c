/* direct.c (sequential) -- the exact repulsion, O(n^2). See src/common/tsne.h.
 *
 * Every pair once (direct_pairs_row in bh.h): half the arithmetic of "every
 * point against all". Measured on k49_norm_10NN: 307 ms against 451 ms, and
 * still faster with 16 threads (59 against 72 ms). */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *gx = calloc((size_t)n, sizeof *gx), *gy = calloc((size_t)n, sizeof *gy);
  if (!x || !y || !gx || !gy) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  double zsum = 0.0;
  for (int64_t i = 0; i < n; i++) {
    bh_sum_t s = direct_pairs_row(i, x, y, n, gx, gy);
    gx[i] += s.fx;
    gy[i] += s.fy;
    zsum += s.z;
  }
  zsum *= 2.0;                          /* every pair counts in both directions */
  for (int64_t i = 0; i < n; i++) {
    Frep[2 * i] = gx[i] / zsum;
    Frep[2 * i + 1] = gy[i] / zsum;
  }
  *Z = zsum;
  free(x); free(y); free(gx); free(gy);
}
