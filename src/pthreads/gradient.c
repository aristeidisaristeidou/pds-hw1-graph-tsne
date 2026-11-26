/* gradient.c (Pthreads) -- βήμα 4: το gradient. Βλ. src/common/tsne.h.
 * Κάθε στοιχείο κοστίζει το ίδιο: ίσα μπλοκ, χωρίς μετρητή. */
#include "pool.h"

typedef struct { const double *Fattr, *Frep; double *grad; } grad_t;

static void grad_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  grad_t *a = c;
  for (int64_t k = lo; k < hi; k++) a->grad[k] = 4.0 * (a->Fattr[k] - a->Frep[k]);
}

void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad) {
  team_t *T = team_current();
  PROF_PHASE(T, PH_GRAD);
  grad_t a = {Fattr, Frep, grad};
  par_static(T, 2 * n, grad_chunk, &a);
}
