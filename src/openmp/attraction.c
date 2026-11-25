/* attraction.c (OpenMP) -- φάση 2: η έλξη. Βλ. src/common/tsne.h.
 *
 * Κάθε γραμμή διαβάζει τον Y (κοινός, μόνο ανάγνωση) και γράφει μόνο τις δύο
 * δικές της θέσεις του Fattr: δύο threads δεν γράφουν ποτέ στην ίδια θέση, οπότε
 * δεν χρειάζεται κανένα κλείδωμα. Το κόστος μιας γραμμής είναι περίπου ο βαθμός
 * της, άρα το μόνο ζήτημα είναι το μοίρασμα (split.h). */
#include "kernels.h"
#include "split.h"

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  default_schedule();
  #pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < G->n; i++) attraction_row(G, P, Y, i, Fattr);
}
