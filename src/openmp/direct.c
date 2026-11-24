/* direct.c (OpenMP) -- the exact repulsion, O(n^2). See src/common/tsne.h.
 *
 * Every pair once (direct_pairs_row in bh.h): row i also gives the opposite
 * force to every k > i, so two threads could write the same gx[k]. Every
 * thread therefore has its own force arrays, added together at the end.
 * Row i has n-i-1 pairs: the rows get shorter, so they are handed out in
 * small pieces to whoever is free (dynamic), not in equal blocks.
 * Measured (prototype, k49_norm_10NN, 16 threads): 59 ms, against 72 ms for
 * "every point against all", which needs no extra arrays. */
#include "bh.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  int p = omp_get_max_threads();
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *g = calloc((size_t)p * 2 * (size_t)n, sizeof *g);   /* thread t: gx, gy */
  if (!x || !y || !g) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  double zsum = 0.0;
  #pragma omp parallel num_threads(p) reduction(+:zsum)
  {
    double *gx = g + (size_t)omp_get_thread_num() * 2 * (size_t)n, *gy = gx + n;
    #pragma omp for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
      bh_sum_t s = direct_pairs_row(i, x, y, n, gx, gy);
      gx[i] += s.fx;
      gy[i] += s.fy;
      zsum += s.z;
    }
  }
  zsum *= 2.0;                          /* every pair counts in both directions */
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    double fx = 0.0, fy = 0.0;
    for (int t = 0; t < p; t++) {
      fx += g[(size_t)t * 2 * n + i];
      fy += g[(size_t)t * 2 * n + n + i];
    }
    Frep[2 * i] = fx / zsum;
    Frep[2 * i + 1] = fy / zsum;
  }
  *Z = zsum;
  free(x); free(y); free(g);
}
