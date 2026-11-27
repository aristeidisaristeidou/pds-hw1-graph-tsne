/* overlap.c (Pthreads) -- επικάλυψη των δύο ανεξάρτητων κλάδων (σημείο 17, επιλογή -overlap).
 *
 *   κλάδος A: β και p_{j|i} -> συμμετρικοποίηση -> έλξη   (ή συμμ. + έλξη μαζί, με -fuse)
 *   κλάδος R: κατασκευή δέντρου -> κέντρα -> walk
 *
 * Κανένας δεν χρειάζεται κάτι από τον άλλον. Οι φάσεις του A περιορίζονται από τη μνήμη και δεν
 * επιταχύνονται μετά τα ~6-8 threads, ενώ το walk επιταχύνεται ως τα 16: με τις δύο ταυτόχρονα,
 * τα threads που αλλιώς θα περίμεναν τη μνήμη κάνουν walk. Στο υλικό αυτό αξίζει ως −35% στο
 * coPapersDBLP (../prototypes/overlap_2026-11-26.txt). Το OpenMP και το Cilk δεν μπόρεσαν με τα
 * δικά τους μέσα (φωλιασμένα parallel: νέα threads σε κάθε βρόχο· cilk_spawn: το work stealing
 * δεν ξέρει ότι ο A δεν θέλει περισσότερους workers).
 *
 * Τα threads μοιράζονται με team_split_run (pool.c): kA στον A, τα υπόλοιπα στον R, και όποια
 * ομάδα τελειώσει πρώτη βοηθά την άλλη στις par_for της. kA: TSNE_OVERLAP_A=<αριθμός>, αλλιώς
 * ο κανόνας της overlap_threads.
 *
 * Οι χρόνοι ανά φάση είναι του κάθε κλάδου, μετρημένοι από τον αρχηγό του· οι δύο κλάδοι
 * επικαλύπτονται, οπότε το άθροισμά τους δεν είναι ο συνολικός χρόνος (αυτόν τον μετρά ο
 * driver). Για τους χρόνους ανά φάση της εκφώνησης τρέχουμε χωρίς -overlap. */
#include "pool.h"
#include <stdlib.h>

typedef struct {
  const csr_t *G;
  double u, *beta, *cond, *unif, *P;
  const double *Y;
  double *Fattr;
  atree_t *at;
  int m, D, fuse;
  double theta, *Frep, *Z;
  double *t;            /* 6 χρόνοι: β, συμμ., έλξη, κατασκευή, κέντρα, walk */
} ov_t;

static void branch_rows(void *c) {
  ov_t *a = c;
  double t0 = now();
  compute_conditional(a->G, a->u, a->beta, a->cond, a->unif);
  a->t[0] = now() - t0;
  t0 = now();
  if (a->fuse) {
    symmetrize_attract(a->G, a->cond, a->unif, a->P, a->Y, a->Fattr);
    a->t[1] = now() - t0;
    a->t[2] = 0.0;
  } else {
    symmetrize(a->G, a->cond, a->unif, a->P);
    a->t[1] = now() - t0;
    t0 = now();
    compute_attraction(a->G, a->P, a->Y, a->Fattr);
    a->t[2] = now() - t0;
  }
}

static void branch_tree(void *c) {
  ov_t *a = c;
  double t0 = now();
  atree_build(a->at, a->Y, a->G->n, a->m, a->D);
  a->t[3] = now() - t0;
  t0 = now();
  atree_centers(a->at);
  a->t[4] = now() - t0;
  t0 = now();
  bh_walk(&a->at->bh, a->theta, a->Frep, a->Z);
  a->t[5] = now() - t0;
}

/* Πόσα threads παίρνει ο κλάδος A: round(p/4) (εγκρίθηκε 27/11). Μετρημένο στα 3 γραφήματα,
 * p = 8-32 (results/timings/pthreads_overlap_2026-11-27.csv): στο coPapersDBLP 0-6% από το
 * καλύτερο kA παντού και -13% έως -17% έναντι του -fuse χωρίς επικάλυψη στα 14-16· στο com-Amazon
 * περίπου ίδιο· στο k49 (όπου το β, με τη διχοτόμηση, είναι υπολογισμός) +9% στα 8, -30% στα 24-32.
 * Η βοήθεια διορθώνει ό,τι δεν πετύχει ο κανόνας (χωρίς αυτήν, kA = 1 στο k49: 15 ms αντί για 8). */
static int overlap_threads(int p) {
  const char *s = getenv("TSNE_OVERLAP_A");
  int k = s ? atoi(s) : (p + 2) / 4;
  if (k < 1) k = 1;
  if (k > p - 1) k = p - 1;
  return k;
}

void overlap_run(const csr_t *G, double u, double *beta, double *cond, double *unif, double *P,
                 const double *Y, double *Fattr, atree_t *at, int m, int D, double theta,
                 double *Frep, double *Z, int fuse, double *t) {
  ov_t a = {G, u, beta, cond, unif, P, Y, Fattr, at, m, D, fuse, theta, Frep, Z, t};
  int p = team_size(team_current());
  team_split_run(overlap_threads(p), branch_rows, branch_tree, &a);
}
