/* attraction.c (OpenMP) -- φάση 2: η έλξη. Βλ. src/common/tsne.h.
 *
 * Κάθε γραμμή διαβάζει τον Y (κοινός, μόνο ανάγνωση) και γράφει μόνο τις δύο
 * δικές της θέσεις του Fattr: δύο threads δεν γράφουν ποτέ στην ίδια θέση, οπότε
 * δεν χρειάζεται κανένα κλείδωμα. Το κόστος μιας γραμμής είναι περίπου ο βαθμός
 * της, άρα το μόνο ζήτημα είναι το μοίρασμα (split.h). */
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
