/* attraction.c (OpenCilk) -- φάση 2: η έλξη. Βλ. src/common/tsne.h.
 * Κάθε γραμμή γράφει μόνο τις δύο δικές της θέσεις του Fattr, οπότε οι γραμμές είναι
 * ανεξάρτητες και το cilk_for μπορεί να τις μοιράσει όπως θέλει (grain.h). */
#include "kernels.h"
#include "grain.h"

typedef struct { const csr_t *G; const double *P, *Y; double *Fattr; int64_t g; } attr_t;

/* Το κομμάτι c: οι γραμμές του (g γραμμές, το τελευταίο λιγότερες). */
static void attr_chunk(int64_t c, void *ctx) {
  attr_t *a = ctx;
  int64_t lo, hi;
  chunk_rows(c, a->g, a->G->n, &lo, &hi);
  for (int64_t i = lo; i < hi; i++) attraction_row(a->G, a->P, a->Y, i, a->Fattr);
}

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  attr_t a = {G, P, Y, Fattr, rows_grain(G)};
  /* Ένα cilk_for πάνω στα κομμάτια των g γραμμών, με grainsize 1: το Cilk δεν ενώνει
   * κομμάτια μεταξύ τους, η μονάδα της κλοπής είναι ακριβώς g γραμμές. Με -overlap το
   * πολύ kA workers ταυτόχρονα (capped_for, grain.h). */
  capped_for(num_chunks(G->n, a.g), attr_chunk, &a);
}
