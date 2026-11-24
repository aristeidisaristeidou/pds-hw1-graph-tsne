/* attraction.c (OpenMP) -- phase 2: the attraction. See src/common/tsne.h.
 * Every row reads Y and writes only its own two entries of Fattr: no two
 * threads write the same place. A row costs about its degree. */
#include "kernels.h"
#include "split.h"

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  if (split_by_nnz()) {
    #pragma omp parallel
    {
      int64_t lo, hi;
      nnz_block(G, omp_get_thread_num(), omp_get_num_threads(), &lo, &hi);
      for (int64_t i = lo; i < hi; i++) attraction_row(G, P, Y, i, Fattr);
    }
  } else {
    #pragma omp parallel for schedule(runtime)
    for (int64_t i = 0; i < G->n; i++) attraction_row(G, P, Y, i, Fattr);
  }
}
