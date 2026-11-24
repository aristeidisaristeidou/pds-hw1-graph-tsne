/* walk.c (OpenMP) -- phase 5: the Barnes-Hut walk. See src/common/tsne.h
 * and src/common/bh.h.
 *
 * Every point on its own; the points in Morton order, so a piece of
 * consecutive points is a piece of the plane, and the thread that takes it
 * finds the same cells in its cache from one point to the next. Points in
 * crowded places walk more cells: OMP_SCHEDULE decides how they are shared
 * (schedule(runtime)). Z: every thread adds its own part (reduction). */
#include "bh.h"

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);

  double zsum = 0.0;
  #pragma omp parallel for schedule(runtime) reduction(+:zsum)
  for (int64_t i = 0; i < B->n; i++) {
    bh_sum_t s = bh_point(B, open2, i);
    int64_t orig = B->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * B->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}
