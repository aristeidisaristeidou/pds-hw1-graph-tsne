/* attraction.c (OpenCilk) -- φάση 2: η έλξη. Βλ. src/common/tsne.h.
 * Κάθε γραμμή γράφει μόνο τις δύο δικές της θέσεις του Fattr, οπότε οι γραμμές είναι
 * ανεξάρτητες και το cilk_for μπορεί να τις μοιράσει όπως θέλει (grain.h). */
#include "kernels.h"
#include "grain.h"

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  int64_t n = G->n, g = rows_grain(G);
  /* Κάθε επανάληψη του cilk_for είναι ένα κομμάτι των g γραμμών. Το grainsize 1 λέει
   * στο Cilk να μην ενώσει κομμάτια μεταξύ τους: η μονάδα της κλοπής είναι ακριβώς g
   * γραμμές. */
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < num_chunks(n, g); c++) {
    int64_t lo, hi;
    chunk_rows(c, g, n, &lo, &hi);
    for (int64_t i = lo; i < hi; i++) attraction_row(G, P, Y, i, Fattr);
  }
}
