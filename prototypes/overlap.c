/* overlap.c -- πρωτότυπο (εκτός repo): κερδίζουμε αν οι δύο ανεξάρτητοι κλάδοι τρέχουν
 * ταυτόχρονα;
 *
 *   κλάδος A: β και p_{j|i} -> συμμετρικοποίηση -> έλξη      (θέλει το γράφημα)
 *   κλάδος R: κατασκευή δέντρου -> κέντρα -> walk              (θέλει μόνο το Y0)
 *
 * Κανένας δεν χρειάζεται κάτι από τον άλλον· μόνο το gradient θέλει και τους δύο. Οι
 * φάσεις του A σταματούν να βελτιώνονται μετά τα 6-8 threads (μνήμη), ενώ το walk
 * βελτιώνεται ως τα 16. Άρα ίσως συμφέρει λίγα threads στον A και τα υπόλοιπα στον R,
 * ταυτόχρονα.
 *
 * Χρησιμοποιεί ΑΚΡΙΒΩΣ τις συναρτήσεις του repo (τα object files της έκδοσης, χωρίς το
 * main.o)· αλλάζει μόνο η σειρά με την οποία καλούνται.
 *
 *   OpenMP: κλάδοι σε δύο φωλιασμένες ομάδες· ο A παίρνει kA threads, ο R τα p - kA.
 *   Cilk:   cilk_spawn του R, ο A στη συνέχεια· το work stealing μοιράζει μόνο του.
 *
 * Σε κάθε γύρο τρέχουν εναλλάξ: πρώτα φάση μετά φάση (όπως το repo), μετά η επικάλυψη
 * για κάθε kA. Τυπώνει διάμεσους (ms): σύνολο, πότε τελείωσε ο A, πότε ο R.
 *
 * Build (από το graph-t-sne/, αφού `make openmp cilk`):
 *   gcc -std=gnu11 -O3 -march=native -ffp-contract=fast -fopenmp -DOMP \
 *       -Isrc/common -Istarter $(pkg-config --cflags matio) ../prototypes/overlap.c \
 *       $(find build/openmp -name "*.o" ! -name main.o) \
 *       $(pkg-config --libs matio) -lm -o ../prototypes/overlap_omp
 *   /opt/opencilk-3.0.0/bin/clang -std=gnu11 -O3 -march=native -ffp-contract=fast \
 *       -fopencilk -DCILK -Isrc/common -Istarter $(pkg-config --cflags matio) \
 *       ../prototypes/overlap.c $(find build/cilk -name "*.o" ! -name main.o) \
 *       $(pkg-config --libs matio) -lm -o ../prototypes/overlap_cilk
 *
 * Τρέξιμο:
 *   OMP_NUM_THREADS=16 ../prototypes/overlap_omp data/<graph> <γύροι> kA1 kA2 ...
 *   CILK_NWORKERS=16   ../prototypes/overlap_cilk data/<graph> <γύροι>
 */
#include "tsne.h"
#include "data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef OMP
#include <omp.h>
#endif
#ifdef CILK
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#endif

typedef struct {
  const csr_t *G;
  const double *Y;
  double u, theta;
  double *beta, *unif, *cond, *P, *Fattr, *Frep, *grad, Z;
  atree_t at;
  double t0, endA, endR;   /* πότε ξεκίνησε η εκτέλεση, πότε τελείωσε κάθε κλάδος */
} run_t;

static void *alloc(size_t count, size_t size) {
  void *p = malloc(count * size);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

/* SKIP=A ή SKIP=R (μόνο για διάγνωση): ο κλάδος αυτός δεν κάνει τίποτα, ώστε ο άλλος να
 * μετρηθεί μόνος του μέσα στη δική του ομάδα. Τα αποτελέσματα τότε δεν ελέγχονται. */
static int skipA, skipR;

static void branch_A(run_t *r) {
  if (skipA) { r->endA = now() - r->t0; return; }
  compute_conditional(r->G, r->u, r->beta, r->cond, r->unif);
  symmetrize(r->G, r->cond, r->unif, r->P);
  compute_attraction(r->G, r->P, r->Y, r->Fattr);
  r->endA = now() - r->t0;
}

static void branch_R(run_t *r) {
  if (skipR) { r->endR = now() - r->t0; return; }
  atree_build(&r->at, r->Y, r->G->n, 16, 16);
  atree_centers(&r->at);
  bh_walk(&r->at.bh, r->theta, r->Frep, &r->Z);
  r->endR = now() - r->t0;
}

/* Όπως το repo: φάση μετά φάση, κάθε φάση με όλα τα threads. */
static double run_serial(run_t *r) {
  r->t0 = now();
  branch_A(r);
  branch_R(r);
  compute_gradient(r->G->n, r->Fattr, r->Frep, r->grad);
  return now() - r->t0;
}

#ifdef OMP
/* Δύο φωλιασμένες ομάδες: το thread 0 της εξωτερικής ομάδας τρέχει τον A με kA threads,
 * το thread 1 τον R με p - kA. Το omp_set_num_threads μέσα στην ομάδα αλλάζει μόνο τα
 * parallel που θα συναντήσει αυτό το thread, άρα και το omp_get_max_threads που
 * χρησιμοποιούν οι φάσεις (grain, μπλοκ). */
static double run_overlap(run_t *r, int p, int kA) {
  r->t0 = now();
  #pragma omp parallel num_threads(2)
  {
    if (omp_get_thread_num() == 0) { omp_set_num_threads(kA);     branch_A(r); }
    else                           { omp_set_num_threads(p - kA); branch_R(r); }
  }
  compute_gradient(r->G->n, r->Fattr, r->Frep, r->grad);
  return now() - r->t0;
}
#endif

#ifdef CILK
/* Ο R ξεκινά με cilk_spawn· ο A τρέχει στη «συνέχεια», που μπορεί να την κλέψει άλλος
 * worker. Μετά τα κομμάτια των cilk_for και των δύο κλάδων τα κλέβει όποιος worker
 * μείνει χωρίς δουλειά. */
static double run_overlap(run_t *r, int p, int kA) {
  (void)p; (void)kA;
  r->t0 = now();
  cilk_spawn branch_R(r);
  branch_A(r);
  cilk_sync;
  compute_gradient(r->G->n, r->Fattr, r->Frep, r->grad);
  return now() - r->t0;
}
#endif

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *x, int k) {
  qsort(x, (size_t)k, sizeof *x, cmp_double);
  return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]);
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s data/<graph> rounds [kA ...]\n", argv[0]); return 1; }
  const char *base = argv[1];
  int rounds = atoi(argv[2]);
#ifdef OMP
  int p = omp_get_max_threads();
  omp_set_max_active_levels(2);           /* επιτρέπει τις φωλιασμένες ομάδες */
  int nk = argc - 3;                      /* 0: μόνο «φάση μετά φάση» */
#else
  int p = (int)__cilkrts_get_nworkers();
  int nk = 1;
#endif
  int *kA = alloc((size_t)(nk > 0 ? nk : 1), sizeof(int));
  kA[0] = 0;
  for (int j = 0; j < nk; j++) kA[j] = argc > 3 + j ? atoi(argv[3 + j]) : 0;

  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, alloc((size_t)W.nnz, sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row);

  run_t r = { .G = &G, .Y = S.Y0, .u = S.u, .theta = S.theta };
  r.beta = alloc((size_t)G.n, sizeof(double));
  r.unif = alloc((size_t)G.n, sizeof(double));
  r.cond = alloc((size_t)G.nnz, sizeof(double));
  r.P = alloc((size_t)G.nnz, sizeof(double));
  r.Fattr = alloc(2 * (size_t)G.n, sizeof(double));
  r.Frep = alloc(2 * (size_t)G.n, sizeof(double));
  r.grad = alloc(2 * (size_t)G.n, sizeof(double));
  double *Fa0 = alloc(2 * (size_t)G.n, sizeof(double));
  double *Fr0 = alloc(2 * (size_t)G.n, sizeof(double));

  /* Δείγματα: [τρόπος][γύρος], τρόπος 0 = φάση μετά φάση, 1..nk = επικάλυψη με kA[j]. */
  int nm = nk + 1;
  double *tot = alloc((size_t)nm * rounds, sizeof(double));
  double *eA = alloc((size_t)nm * rounds, sizeof(double));
  double *eR = alloc((size_t)nm * rounds, sizeof(double));

  /* NOSERIAL=1: καθόλου «φάση μετά φάση» σε αυτή τη διεργασία, ούτε στην προθέρμανση. Στο
   * OpenMP οι σειριακές εκτελέσεις αφήνουν μια ομάδα p threads της libgomp, που μετά
   * περιμένουν (spin) ενώ τρέχουν οι φωλιασμένες ομάδες της επικάλυψης. */
  /* START_AT=<δευτερόλεπτα από το 1970>: περιμένει ως τότε (μετά το διάβασμα), ώστε δύο
   * διεργασίες να ξεκινήσουν τις μετρήσεις τους μαζί. */
  if (getenv("START_AT")) {
    double at = atof(getenv("START_AT"));
    struct timespec ts;
    do { clock_gettime(CLOCK_REALTIME, &ts); } while (ts.tv_sec + 1e-9 * ts.tv_nsec < at);
  }
  const char *skip = getenv("SKIP");
  skipA = skip && !strcmp(skip, "A");
  skipR = skip && !strcmp(skip, "R");
  int noserial = getenv("NOSERIAL") && atoi(getenv("NOSERIAL"));
  /* Προθέρμανση και τιμές αναφοράς για τον έλεγχο. */
  if (noserial) run_overlap(&r, p, kA[0]); else run_serial(&r);
  memcpy(Fa0, r.Fattr, 2 * (size_t)G.n * sizeof(double));
  memcpy(Fr0, r.Frep, 2 * (size_t)G.n * sizeof(double));
  double Z0 = r.Z, frmax = 0;
  for (int64_t q = 0; q < 2 * G.n; q++) if (fabs(Fr0[q]) > frmax) frmax = fabs(Fr0[q]);
  for (int j = 0; j < nk; j++) run_overlap(&r, p, kA[j]);

  int ok = 1;
  double maxda = 0, maxdr = 0, maxdz = 0;   /* η μεγαλύτερη διαφορά από την προθέρμανση */
  for (int k = 0; k < rounds; k++) {
    for (int mth = noserial ? 1 : 0; mth < nm; mth++) {
      double t = mth == 0 ? run_serial(&r) : run_overlap(&r, p, kA[mth - 1]);
      tot[mth * rounds + k] = t; eA[mth * rounds + k] = r.endA; eR[mth * rounds + k] = r.endR;
      /* Ίδιο αποτέλεσμα; Οι δυνάμεις ανά γραμμή/σημείο δεν εξαρτώνται από το πόσα
       * threads τις υπολόγισαν· το Z αλλάζει μόνο στη στρογγύλευση (άλλη σειρά πρόσθεσης). */
      double da = 0, dr = 0;
      for (int64_t q = 0; q < 2 * G.n; q++) {
        if (fabs(r.Fattr[q] - Fa0[q]) > da) da = fabs(r.Fattr[q] - Fa0[q]);
        if (fabs(r.Frep[q] - Fr0[q]) > dr) dr = fabs(r.Frep[q] - Fr0[q]);
      }
      if (da > maxda) maxda = da;
      if (dr > maxdr) maxdr = dr;
      if (fabs(r.Z - Z0) / Z0 > maxdz) maxdz = fabs(r.Z - Z0) / Z0;
      /* Το F_rep διαιρείται με το Z, άρα παίρνει τη στρογγύλευσή του: σχετικά 1e-12 αρκεί. */
      if (da > 0 || dr > 1e-12 * frmax || fabs(r.Z - Z0) > 1e-12 * Z0) ok = 0;
    }
  }

  printf("%s n=%lld nnz=%lld p=%d rounds=%d results %s, Z err vs ref %.2e\n", base,
         (long long)G.n, (long long)G.nnz, p, rounds, ok ? "equal (F_attr bitwise, F_rep and Z up to 1e-12)" : "DIFFERENT",
         fabs(r.Z - R.Z) / R.Z);
  printf("  max diff from warm-up: Fattr %.3e, Frep %.3e, Z (relative) %.3e\n", maxda, maxdr, maxdz);
  for (int mth = noserial ? 1 : 0; mth < nm; mth++) {
    double a = median(eA + mth * rounds, rounds), b = median(eR + mth * rounds, rounds);
    double t = median(tot + mth * rounds, rounds);
    if (mth == 0) printf("  serial        total %8.2f   A %7.2f   R ends at %7.2f\n", 1e3 * t, 1e3 * a, 1e3 * b);
#ifdef OMP
    else printf("  overlap kA=%-2d total %8.2f   A ends %7.2f   R ends %7.2f\n", kA[mth - 1], 1e3 * t, 1e3 * a, 1e3 * b);
#else
    else printf("  overlap       total %8.2f   A ends %7.2f   R ends %7.2f\n", 1e3 * t, 1e3 * a, 1e3 * b);
#endif
    printf("csv,%s,%d,%s,%d,%.4f,%.4f,%.4f\n", base, p,
#ifdef OMP
           "omp",
#else
           "cilk",
#endif
           mth == 0 ? -1 : kA[mth - 1], 1e3 * t, 1e3 * a, 1e3 * b);
  }
  return 0;
}
