/* direct.c (σειριακό) -- η ακριβής άπωση, O(n^2). Βλ. src/common/tsne.h.
 *
 * Κάθε ζεύγος μία φορά (direct_pairs_block, bh.h): οι μισές πράξεις από το «κάθε
 * σημείο με όλα». Στο k49_norm_10NN: 307 έναντι 451 ms, και με 16 threads, όπου
 * θέλει πίνακες ανά thread, πάλι ταχύτερο (59 έναντι 72 ms, πρωτότυπο).
 * Σε μπλοκ γραμμών και κομμάτια σημείων (tiling, bh.h), όπως οι παράλληλες εκδόσεις:
 * ίδιος υπολογισμός παντού, ίδια bit με τα Pthreads στο 1 thread. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *gx = calloc((size_t)n, sizeof *gx), *gy = calloc((size_t)n, sizeof *gy);
  if (!x || !y || !gx || !gy) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  /* Από ζεύγη (x, y) σε δύο χωριστούς πίνακες, για τη διανυσματοποίηση. */
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  /* Μπλοκ-μπλοκ, και το z αθροίζεται ανά μπλοκ: ίδια σειρά προσθέσεων με τα κομμάτια
   * των παράλληλων εκδόσεων, άρα ίδια bit με τα Pthreads στο 1 thread. */
  const int64_t C = direct_tile(n);
  double zsum = 0.0;
  for (int64_t lo = 0; lo < n; lo += DIRECT_ROWS)
    zsum += direct_pairs_block(lo, lo + DIRECT_ROWS < n ? lo + DIRECT_ROWS : n, C, x, y, n, gx, gy);
  zsum *= 2.0;                          /* κάθε ζεύγος μετρά και προς τις δύο μεριές */
  for (int64_t i = 0; i < n; i++) {
    Frep[2 * i] = gx[i] / zsum;
    Frep[2 * i + 1] = gy[i] / zsum;
  }
  *Z = zsum;
  free(x); free(y); free(gx); free(gy);
}
