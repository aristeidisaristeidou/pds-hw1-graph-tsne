/* attraction.c (Pthreads) -- φάση 2: η έλξη. Βλ. src/common/tsne.h.
 * Κάθε γραμμή γράφει μόνο τις δύο δικές της θέσεις του Fattr, άρα κανένα κλείδωμα· το
 * κόστος της είναι ~ο βαθμός της, οπότε δυναμικό μοίρασμα με τον κανόνα του grain.h. */
#include "kernels.h"
#include "pool.h"
#include "grain.h"

typedef struct { const csr_t *G; const double *P, *Y; double *F; } attr_t;

static void attr_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  attr_t *a = c;
  for (int64_t i = lo; i < hi; i++) attraction_row(a->G, a->P, a->Y, i, a->F);
}

void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr) {
  team_t *T = team_current();
  PROF_PHASE(T, PH_ATTR);
  attr_t a = {G, P, Y, Fattr};
  par_for(T, G->n, rows_grain(G, team_size(T)), attr_chunk, &a, 0);
}
