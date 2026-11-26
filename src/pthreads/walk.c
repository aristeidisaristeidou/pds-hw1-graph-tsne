/* walk.c (Pthreads) -- φάση 5: το walk του Barnes-Hut. Βλ. src/common/tsne.h, bh.h.
 *
 * Κομμάτια 64 διαδοχικών σημείων (σε σειρά Morton: γειτονικά σημεία, ίδια κελιά στην
 * cache) από τον κοινό μετρητή. Το Z: κάθε thread το αθροίζει στη θέση του (team_slot), και
 * ο αρχηγός προσθέτει τις θέσεις με τη σειρά 0, 1, ... (σημείο 5). Μέσα στο κομμάτι το
 * άθροισμα γίνεται σε τοπική μεταβλητή που ξεκινά από τη θέση, άρα με 1 thread η σειρά των
 * προσθέσεων είναι ακριβώς η σειριακή, και το Z ίδιο bit προς bit με το seq. Με πολλά threads
 * το ποια κομμάτια παίρνει καθένα αλλάζει από εκτέλεση σε εκτέλεση, οπότε το Z αλλάζει στο
 * τελευταίο ψηφίο, όπως στο OpenMP. */
#include "bh.h"
#include "pool.h"
#include "grain.h"

typedef struct { team_t *T; const bhtree_t *B; const double *open2; double *Frep; } walk_t;

static void walk_chunk(int64_t lo, int64_t hi, int t, void *c) {
  walk_t *a = c;
  double *slot = team_slot(a->T, t);
  double z = slot[0];
  for (int64_t i = lo; i < hi; i++) {
    bh_sum_t s = bh_point(a->B, a->open2, i);
    int64_t orig = a->B->perm[i];
    a->Frep[2 * orig] = s.fx;
    a->Frep[2 * orig + 1] = s.fy;
    z += s.z;
  }
  slot[0] = z;
}

typedef struct { double *Frep; double z; } scale_t;

static void scale_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  scale_t *a = c;
  for (int64_t k = lo; k < hi; k++) a->Frep[k] /= a->z;
}

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  team_t *T = team_current();
  PROF_PHASE(T, PH_WALK);
  int p = team_size(T);
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);

  /* Όλες οι θέσεις της δεξαμενής, όχι μόνο των μελών: με επικάλυψη βοηθούν και threads της
   * άλλης ομάδας (pool.c), με δικές τους θέσεις. Χωρίς επικάλυψη οι επιπλέον είναι 0. */
  int ns = team_nslots(T);
  for (int g = 0; g < ns; g++) team_slot_at(T, g)[0] = 0.0;
  walk_t a = {T, B, open2, Frep};
  par_for(T, B->n, points_grain(B->n, p), walk_chunk, &a, 0);
  double zsum = 0.0;
  for (int g = 0; g < ns; g++) zsum += team_slot_at(T, g)[0];

  /* Δεύτερο πέρασμα: το Z είναι γνωστό μόνο τώρα. Ίσο κόστος, ίσα μπλοκ. */
  scale_t s = {Frep, zsum};
  par_static(T, 2 * B->n, scale_chunk, &s);
  *Z = zsum;
}
