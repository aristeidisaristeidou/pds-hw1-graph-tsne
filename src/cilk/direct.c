/* direct.c (OpenCilk) -- η ακριβής άπωση, O(n^2), κάθε ζεύγος μία φορά. Γιατί χρειάζονται
 * πίνακες δυνάμεων ανά worker: βλ. src/openmp/direct.c.
 *
 * Το Cilk δεν μας λέει κανονικά ποιος worker τρέχει (το __cilkrts_get_worker_number είναι
 * «deprecated», γιατί σε κώδικα με spawn μέσα του ο worker μπορεί να αλλάξει στη μέση).
 * Εδώ είναι ασφαλές: το σώμα ενός κομματιού δεν κάνει spawn, οπότε όλο το κομμάτι τρέχει
 * στον ίδιο worker, και γράφει μόνο στους πίνακες εκείνου. */
#include "bh.h"
#include "grain.h"
#include "sum.h"
#include <stdio.h>
#include <stdlib.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static inline unsigned worker_id(void) { return __cilkrts_get_worker_number(); }
#pragma clang diagnostic pop

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  int p = (int)__cilkrts_get_nworkers();
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *g = calloc((size_t)p * 2 * (size_t)n, sizeof *g);   /* worker w: gx, μετά gy */
  if (!x || !y || !g) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  cilk_for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }

  /* Κομμάτια των 64 γραμμών, που κλέβονται ελεύθερα: οι πρώτες γραμμές έχουν πολύ
   * περισσότερα ζεύγη από τις τελευταίες (n-i-1). */
  const int64_t gr = 64;
  double cilk_reducer(sum_zero, sum_add) zsum = 0.0;
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < num_chunks(n, gr); c++) {
    int64_t lo, hi;
    chunk_rows(c, gr, n, &lo, &hi);
    double *gx = g + (size_t)worker_id() * 2 * (size_t)n, *gy = gx + n;
    double z = 0.0;
    for (int64_t i = lo; i < hi; i++) {
      bh_sum_t s = direct_pairs_row(i, x, y, n, gx, gy);
      gx[i] += s.fx;
      gy[i] += s.fy;
      z += s.z;
    }
    zsum += z;
  }
  double zt = 2.0 * zsum;                      /* κάθε ζεύγος μετρά και προς τις δύο μεριές */
  cilk_for (int64_t i = 0; i < n; i++) {
    double fx = 0.0, fy = 0.0;
    for (int t = 0; t < p; t++) {
      fx += g[(size_t)t * 2 * n + i];
      fy += g[(size_t)t * 2 * n + n + i];
    }
    Frep[2 * i] = fx / zt;
    Frep[2 * i + 1] = fy / zt;
  }
  *Z = zt;
  free(x); free(y); free(g);
}
