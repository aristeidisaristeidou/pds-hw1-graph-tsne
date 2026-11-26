/* walk.c (OpenCilk) -- φάση 5: το walk του Barnes-Hut. Βλ. src/common/bh.h, και το
 * src/openmp/walk.c για το γιατί κομμάτια ΔΙΑΔΟΧΙΚΩΝ σημείων (σειρά Morton).
 * Κομμάτια των g σημείων (grain.h)· το Z με reducer (sum.h). */
#include "bh.h"
#include "grain.h"
#include "sum.h"

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);

  int64_t n = B->n, g = points_grain(n);
  double cilk_reducer(sum_zero, sum_add) zsum = 0.0;
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < num_chunks(n, g); c++) {
    int64_t lo, hi;
    chunk_rows(c, g, n, &lo, &hi);
    double z = 0.0;                            /* τοπικό άθροισμα του κομματιού */
    for (int64_t i = lo; i < hi; i++) {
      bh_sum_t s = bh_point(B, open2, i);
      int64_t orig = B->perm[i];
      Frep[2 * orig] = s.fx;
      Frep[2 * orig + 1] = s.fy;
      z += s.z;
    }
    zsum += z;                                 /* μία πρόσβαση στον reducer ανά κομμάτι */
  }
  double z = zsum;
  cilk_for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= z;
  *Z = z;
}
