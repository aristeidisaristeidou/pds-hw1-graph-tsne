/* direct.c (OpenMP) -- η ακριβής άπωση, O(n^2). Βλ. src/common/tsne.h.
 *
 * Κάθε ζεύγος μία φορά (direct_pairs_block, bh.h). Η δυσκολία: η γραμμή i δίνει την
 * αντίθετη δύναμη και σε κάθε k > i, άρα δύο threads μπορεί να γράψουν στο ίδιο
 * gx[k] ταυτόχρονα (race condition). Η λύση εδώ: κάθε thread έχει τους ΔΙΚΟΥΣ ΤΟΥ
 * πίνακες δυνάμεων, και στο τέλος τους προσθέτουμε όλους. Κοστίζει μνήμη 2n ανά
 * thread, αλλά κανένα κλείδωμα ή atomic μέσα στον εσωτερικό βρόχο.
 *
 * Η γραμμή i έχει n-i-1 ζεύγη: οι πρώτες είναι μακριές, οι τελευταίες σχεδόν
 * άδειες. Με ίσα μπλοκ το πρώτο thread θα είχε τη μεγαλύτερη δουλειά, οπότε τις
 * δίνουμε λίγες-λίγες σε όποιον είναι ελεύθερος (dynamic).
 *
 * Πρωτότυπο (k49_norm_10NN, 16 threads): 59 ms, έναντι 72 για το «κάθε σημείο με
 * όλα», που δεν θέλει επιπλέον πίνακες.
 *
 * Μία δουλειά = ένα μπλοκ DIRECT_ROWS γραμμών, με tiling μέσα του (bh.h): το μπλοκ
 * περνά τα σημεία σε κομμάτια που μένουν στην L1, ώστε να μη διαβάζει κάθε γραμμή
 * ξανά όλους τους πίνακες από την L3. */
#include "bh.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  int p = omp_get_max_threads();
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *g = calloc((size_t)p * 2 * (size_t)n, sizeof *g);   /* thread t: gx, μετά gy */
  if (!x || !y || !g) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  double zsum = 0.0;
  const int64_t C = direct_tile(n), nb = (n + DIRECT_ROWS - 1) / DIRECT_ROWS;
  /* num_threads(p): ακριβώς όσα threads έχουν πίνακα στο g. */
  #pragma omp parallel num_threads(p) reduction(+:zsum)
  {
    double *gx = g + (size_t)omp_get_thread_num() * 2 * (size_t)n, *gy = gx + n;
    #pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nb; b++) {
      int64_t lo = b * DIRECT_ROWS, hi = lo + DIRECT_ROWS < n ? lo + DIRECT_ROWS : n;
      zsum += direct_pairs_block(lo, hi, C, x, y, n, gx, gy);
    }
  }
  zsum *= 2.0;                          /* κάθε ζεύγος μετρά και προς τις δύο μεριές */
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    /* Το σημείο i: άθροισμα πάνω στους πίνακες όλων των threads. */
    double fx = 0.0, fy = 0.0;
    for (int t = 0; t < p; t++) {
      fx += g[(size_t)t * 2 * n + i];
      fy += g[(size_t)t * 2 * n + n + i];
    }
    Frep[2 * i] = fx / zsum;
    Frep[2 * i + 1] = fy / zsum;
  }
  *Z = zsum;
  free(x); free(y); free(g);
}
