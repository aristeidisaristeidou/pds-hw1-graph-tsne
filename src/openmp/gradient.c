/* gradient.c (OpenMP) -- step 4: the gradient. See src/common/tsne.h. */
#include "tsne.h"

void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad) {
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * n; k++)
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
}
