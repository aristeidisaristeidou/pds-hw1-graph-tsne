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
 * Πότε: μόνο όταν p > φυσικοί πυρήνες (απόφαση του χρήστη, 27/11). Ως τότε κάθε worker έχει δικό
 * του πυρήνα και οι φάσεις του A ακόμα κλιμακώνουν, οπότε η επικάλυψη δεν έχει κενά να γεμίσει και
 * προσθέτει μόνο ανταγωνισμό: στο k49 (ο A είναι υπολογισμός, η διχοτόμηση του β) +9% στα 6 και 8
 * threads, στο com-Amazon +3% στα 8, έναντι -fuse χωρίς επικάλυψη· από τα 10 ίση ή ταχύτερη παντού
 * (coPapersDBLP -10 έως -19%), results/timings/ablation_2026-11-27_cilk_overlap_compare.txt. Το
 * κόστος της επιλογής: ως τους 8 χάνεται κάποιο κέρδος σε γραφήματα με βαρύ A μνήμης (synthC1h στα
 * 8: -8%). Κάτω από το όριο, ή με 1 worker, οι κλάδοι τρέχουν ο ένας μετά τον άλλο (όπως χωρίς
 * -overlap). TSNE_OVERLAP=always: επικάλυψη σε κάθε p (για μετρήσεις).
 *
 * Οι χρόνοι ανά φάση είναι του κάθε κλάδου· οι κλάδοι επικαλύπτονται, οπότε το άθροισμά τους
 * δεν είναι ο συνολικός χρόνος (αυτόν τον μετρά ο driver). */
#include "tsne.h"
#include "grain.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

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

/* Οι φυσικοί πυρήνες: πόσα διαφορετικά ζεύγη (package, core_id) έχουν οι online CPU (Linux, /sys·
 * εδώ 16 CPU σε 8 πυρήνες). Αν δεν διαβάζονται: όσες οι λογικές CPU (τότε επικάλυψη μόνο με
 * περισσότερους workers από CPU: η συντηρητική επιλογή). Μία φορά ανά εκτέλεση του προγράμματος. */
static int physical_cores(void) {
  static int cached = 0;
  if (cached) return cached;
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  if (n < 1) n = 1;
  long key[1024];
  int seen = 0;
  for (long c = 0; c < n && c < 1024; c++) {
    long v[2];
    const char *what[2] = {"core_id", "physical_package_id"};
    for (int w = 0; w < 2; w++) {
      char path[128];
      snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/topology/%s", c, what[w]);
      FILE *f = fopen(path, "r");
      int ok = f && fscanf(f, "%ld", &v[w]) == 1;
      if (f) fclose(f);
      if (!ok) return cached = (int)n;
    }
    long k = v[1] * 1048576 + v[0];
    int dup = 0;
    for (int i = 0; i < seen; i++) dup |= key[i] == k;
    if (!dup) key[seen++] = k;
  }
  return cached = seen > 0 ? seen : (int)n;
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
  const char *e = getenv("TSNE_OVERLAP");
  int always = e && !strcmp(e, "always");
  if (p < 2 || (p <= physical_cores() && !always)) {   /* ο ένας κλάδος μετά τον άλλο */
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
