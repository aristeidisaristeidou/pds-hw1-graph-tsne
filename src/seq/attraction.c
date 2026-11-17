/* attraction.c (sequential) -- phase 2: the attraction. See src/common/tsne.h. */
#include "tsne.h"

void compute_attraction(const graph_t *W, const double *P, const double *Y, double *Fattr) {
  /* Every row reads Y and writes only its own two entries of Fattr. */
  for (int64_t i = 0; i < W->n; i++)
    attraction_row(W, P, Y, i, Fattr);
}
