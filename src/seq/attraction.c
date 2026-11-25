/* attraction.c (σειριακό) -- φάση 2: η έλξη. Βλ. src/common/tsne.h. */
#include "kernels.h"

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  /* Κάθε γραμμή διαβάζει τον Y και γράφει μόνο τις δύο δικές της θέσεις του
   * Fattr. Άρα οι επαναλήψεις είναι ανεξάρτητες: στις παράλληλες εκδόσεις
   * αλλάζει μόνο το ποιος κάνει ποια γραμμή. */
  for (int64_t i = 0; i < G->n; i++)
    attraction_row(G, P, Y, i, Fattr);
}
