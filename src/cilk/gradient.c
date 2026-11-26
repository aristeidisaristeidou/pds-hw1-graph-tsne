/* gradient.c (OpenCilk) -- βήμα 4: το gradient. Ίσο κόστος ανά στοιχείο: απλό cilk_for,
 * με το grainsize που διαλέγει το Cilk. */
#include "tsne.h"
#include <cilk/cilk.h>

void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad) {
  cilk_for (int64_t k = 0; k < 2 * n; k++)
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
}
