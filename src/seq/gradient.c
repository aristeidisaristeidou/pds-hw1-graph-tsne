/* gradient.c (σειριακό) -- βήμα 4: το gradient. Βλ. src/common/tsne.h. */
#include "tsne.h"

void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad) {
  /* Ένας βρόχος για x και y μαζί (2n τιμές): η πράξη είναι ίδια. Ο compiler τον
   * διανυσματοποιεί μόνος του. */
  for (int64_t k = 0; k < 2 * n; k++)
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
}
