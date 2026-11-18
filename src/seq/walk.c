/* walk.c (sequential) -- phase 5: the Barnes-Hut walk, for either tree.
 * See src/common/tsne.h and src/common/bh.h. */
#include "bh.h"

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);

  /* Every point on its own, in Morton order (consecutive points walk almost
   * the same cells: 1.7-2.2 times faster than the original order). */
  double zsum = 0.0;
  for (int64_t i = 0; i < B->n; i++) {
    bh_sum_t s = bh_point(B, open2, i);
    int64_t orig = B->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  for (int64_t k = 0; k < 2 * B->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}
