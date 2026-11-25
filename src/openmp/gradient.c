/* gradient.c (OpenMP) -- βήμα 4: το gradient. Βλ. src/common/tsne.h.
 * Εδώ static: κάθε επανάληψη κοστίζει το ίδιο, οπότε ίσα κομμάτια είναι η δίκαιη
 * μοιρασιά, χωρίς συντονισμό ανάμεσα στα threads. */
#include "tsne.h"

void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad) {
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * n; k++)
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
}
