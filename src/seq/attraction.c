/* attraction.c (sequential) -- phase 2: the attraction. See src/common/tsne.h. */
#include "kernels.h"

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  /* Every row reads Y and writes only its own two entries of Fattr. */
  for (int64_t i = 0; i < G->n; i++)
    attraction_row(G, P, Y, i, Fattr);
}
