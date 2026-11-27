/* overlap.c (OpenCilk) -- επικάλυψη των δύο ανεξάρτητων κλάδων (επιλογή -overlap), όπως στα
 * Pthreads (src/pthreads/overlap.c, όπου εξηγείται γιατί αξίζει):
 *
 *   πρώτα, με όλους τους workers: β και p_{j|i}
 *   κλάδος A: συμμετρικοποίηση -> έλξη   (ή συμμ. + έλξη μαζί, με -fuse)
 *   κλάδος R: κατασκευή δέντρου -> κέντρα -> walk
 *
 * Το β πριν από τη διάσπαση (27/11 βράδυ, όπως στα Pthreads, όπου εξηγείται): είναι υπολογισμός και
 * κλιμακώνει, οπότε δίπλα στον R δεν είχε τι να κερδίσει· ο R πρέπει να συναντά τη συμμετρικοποίηση
 * και την έλξη, που περιμένουν τη μνήμη.
 *
 * Στο Cilk: cilk_spawn του R, και ο A στη «συνέχεια» (την κλέβει άλλος worker). Μόνο αυτό
 * δεν αρκεί (πρωτότυπο 26/11, ../prototypes/overlap_2026-11-26.txt: coPapersDBLP 120 -> 119 ms):
 * το work stealing στέλνει στον A όσους workers στέλνει και στον R, αλλά ο A δεν επιταχύνεται
 * μετά τα ~6-8. Γι' αυτό οι βρόχοι του A περνούν από την capped_for (grain.h): το πολύ kA
 * workers ταυτόχρονα (kA σκέλη, που παίρνουν κομμάτια από κοινό μετρητή, όπως το par_for των
 * Pthreads), και όλοι όταν τελειώσει ο R (σημαία OV_R_DONE). Ποιος worker πάει πού το αποφασίζει
 * πάντα το work stealing του Cilk.
 *
 * kA: ο κανόνας των Pthreads, round(p/4) (TSNE_OVERLAP_A=<αριθμός> για μετρήσεις)· μετρήθηκε και
 * στο Cilk (k49, com-Amazon, coPapersDBLP, synthC1h, p = 4/8/15/16): 0-8% από το καλύτερο kA, παντού
 * μέσα στον θόρυβο (results/timings/ablation_2026-11-27_cilk_ka_rule.txt).
 *
 * Σε κάθε p (με 1 worker οι κλάδοι τρέχουν ο ένας μετά τον άλλο). Ιστορικό: όσο το β ήταν μέσα στον
 * A, η επικάλυψη έχανε στα 6-8 workers (k49 +9%, com-Amazon +3%), και για λίγο υπήρχε όριο «μόνο όταν
 * p > φυσικοί πυρήνες»· με το β πρώτο, σε p = 2-10, 5 γραφήματα, 6 γύρους, τίποτα πιο αργό από το -fuse
 * πέρα από τον θόρυβο (results/timings/ablation_2026-11-27_cilk_smallp_compare.txt), και το όριο βγήκε
 * (απόφαση του χρήστη, 27/11). Μέσα στον θόρυβο αλλά σταθερό: synth1M_w στα 4 +4% (η συμμετρικοποίηση
 * με μετρητές σε p μεγάλα μπλοκ: με kA = 1 η βοήθεια μπαίνει μόνο ανάμεσα στα μπλοκ).
 *
 * Οι χρόνοι ανά φάση είναι του κάθε κλάδου· οι κλάδοι επικαλύπτονται, οπότε το άθροισμά τους
 * δεν είναι ο συνολικός χρόνος (αυτόν τον μετρά ο driver). */
#include "tsne.h"
#include "grain.h"

int OV_CAP = 0;
atomic_int OV_R_DONE = 0;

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

static void branch_rows(ov_t *a) {
  double t0 = now();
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

static void branch_tree(ov_t *a) {
  double t0 = now();
  atree_build(a->at, a->Y, a->G->n, a->m, a->D);
  a->t[3] = now() - t0;
  t0 = now();
  atree_centers(a->at);
  a->t[4] = now() - t0;
  t0 = now();
  bh_walk(&a->at->bh, a->theta, a->Frep, a->Z);
  a->t[5] = now() - t0;
  /* Από εδώ οι βρόχοι του A δέχονται όλους τους workers (capped_for). */
  atomic_store_explicit(&OV_R_DONE, 1, memory_order_relaxed);
}

/* Πόσα σκέλη παίρνει ο κλάδος A: round(p/4), όπως στα Pthreads. */
static int overlap_ways(int p) {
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
  int p = (int)__cilkrts_get_nworkers();
  /* Το β πρώτο, με όλους τους workers (OV_CAP = 0 εδώ: κανονικό cilk_for)· βλ. την αρχή. */
  double t0 = now();
  compute_conditional(G, u, beta, cond, unif);
  t[0] = now() - t0;
  if (p < 2) {                     /* ένας worker: ο ένας κλάδος μετά τον άλλο */
    branch_rows(&a);
    branch_tree(&a);
    atomic_store_explicit(&OV_R_DONE, 0, memory_order_relaxed);
    return;
  }
  OV_CAP = overlap_ways(p);
  atomic_store_explicit(&OV_R_DONE, 0, memory_order_relaxed);
  cilk_spawn branch_tree(&a);
  branch_rows(&a);
  cilk_sync;
  OV_CAP = 0;                      /* μετά (gradient, επόμενη εκτέλεση): κανονικοί βρόχοι */
  atomic_store_explicit(&OV_R_DONE, 0, memory_order_relaxed);
}
