/* main.c -- ο driver, ο ίδιος για όλες τις εκδόσεις.
 *
 *   ./build/tsne_<version> data/<graph> [-t reps] [-tree fixed|adaptive]
 *        [-L levels] [-m points] [-D depth] [-theta angle] [-direct] [-fuse] [-overlap]
 *        [-noref] [-o directory]
 *
 * Διαβάζει το γράφημα, το δοσμένο Y0 και τις τιμές αναφοράς (ref), υπολογίζει το
 * gradient και συγκρίνει με το ref.
 *
 * Χρόνοι (-t reps): ολόκληρος ο υπολογισμός, όλες οι φάσεις με τη σειρά τους,
 * τρέχει μία φορά για προθέρμανση (εκεί δεσμεύεται και «αγγίζεται» πρώτη φορά η
 * μνήμη, που κοστίζει πολύ) και μετά `reps` φορές. Τυπώνονται ο διάμεσος και το
 * ελάχιστο κάθε φάσης.
 *
 * Γιατί ολόκληρες εκτελέσεις και όχι η ίδια φάση πολλές φορές στη σειρά: έτσι κάθε
 * φάση βρίσκει στις caches ό,τι της άφησε η προηγούμενη, όπως σε πραγματική
 * εκτέλεση. Αλλιώς βρίσκει τα δικά της δεδομένα έτοιμα και φαίνεται ταχύτερη απ'
 * ό,τι είναι (κατασκευή του fixed στο com-Amazon: 8 ms στη σειρά, 18 στ' αλήθεια).
 * Χωρίς -t: μία εκτέλεση, χωρίς χρόνους.
 *
 *   -tree adaptive : (προεπιλογή) φύλλα με το πολύ m σημεία, το πολύ D επίπεδα
 *   -tree fixed    : μόνο στο seq, για σύγκριση· πλέγμα 2^L x 2^L φύλλων, ένα κελί
 *                    με το πολύ m σημεία αθροίζεται απευθείας αντί να ανοίξει
 *   -theta         : αντί για το theta των δεδομένων (0: το ακριβές άθροισμα)
 *   -direct        : και η ακριβής άπωση O(n^2), και πόσο απέχει το Barnes-Hut
 *   -fuse          : συμμετρικοποίηση και έλξη σε ένα πέρασμα (kernels.h): ίδιο αποτέλεσμα,
 *                    λιγότερη κίνηση μνήμης. Ο χρόνος και των δύο πάει στη γραμμή «P:
 *                    symmetrize» και η «attraction» βγαίνει 0. Για τους χρόνους ανά φάση της
 *                    εκφώνησης τρέχουμε χωρίς -fuse· με -fuse, για τον ελάχιστο συνολικό.
 *   -overlap       : μόνο Pthreads και Cilk: οι δύο ανεξάρτητοι κλάδοι (P + έλξη, δέντρο + walk)
 *                    ταυτόχρονα: σε δύο ομάδες threads (src/pthreads/overlap.c), ή με cilk_spawn
 *                    και το πολύ kA workers στους βρόχους του P (src/cilk/overlap.c). Οι χρόνοι
 *                    ανά φάση είναι του κάθε κλάδου και επικαλύπτονται· ο συνολικός είναι η
 *                    γραμμή «total (wall)». Μόνο με το adaptive δέντρο.
 *
 * Σε κάθε εκτέλεση μετριέται και ο συνολικός χρόνος ως ρολόι (total, wall): χωρίς -overlap
 * είναι περίπου το άθροισμα των φάσεων· με -overlap είναι ο μόνος που μετρά.
 *   -noref         : χωρίς τιμές αναφοράς (<graph>-ref.mat): για γραφήματα που δεν τις έχουν,
 *                    π.χ. τα συνθετικά του τεστ αντοχής (scripts/make_synthetic.py)· οι εκδόσεις
 *                    τότε συγκρίνονται μεταξύ τους με -o και scripts/check_outputs.py
 *   -o directory   : αποθήκευση των beta, Fattr, Frep (.bin) και Z (.txt)
 */
#include "tsne.h"
#include "data.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* malloc που σταματά το πρόγραμμα αν δεν υπάρχει μνήμη. */
static void *alloc(size_t count, size_t size) {
  void *p = malloc(count * size);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

/* Οι φάσεις που χρονομετρούνται. Το NPHASE, τελευταίο, βγαίνει ίσο με το πλήθος τους. */
enum { T_COND, T_SYM, T_ATTR, T_BUILD, T_CENTERS, T_WALK, T_GRAD, NPHASE };
static const char *PHASE[NPHASE] = {
  "P: beta and p_j|i", "P: symmetrize", "attraction",
  "tree: build", "tree: centers", "tree: walk", "gradient"};

/* Ό,τι χρειάζεται και ό,τι παράγει μία εκτέλεση. */
typedef struct {
  const csr_t *G;
  const double *Y;
  double u, theta;
  int adaptive, L, m, D, fuse, overlap;
  double *beta, *unif, *cond, *P, *Fattr, *Frep, *grad, Z;
  ftree_t ft;
  atree_t at;
} run_t;

/* Όλος ο υπολογισμός μία φορά· t[φάση] = ο χρόνος της σε δευτερόλεπτα. Εδώ φαίνεται
 * όλη η ροή του προγράμματος: P -> έλξη -> δέντρο -> κέντρα -> walk -> gradient.
 * Ποια έκδοση (seq, openmp, ...) εκτελείται το αποφασίζει το build: οι συναρτήσεις
 * έχουν το ίδιο όνομα σε όλες. */
static double run_once(run_t *r, double *t) {
  const csr_t *G = r->G;
  double t0, start = now();
#ifdef TSNE_HAVE_OVERLAP
  if (r->overlap) {   /* -overlap: οι δύο κλάδοι ταυτόχρονα, μετά το gradient */
    double tt[6];
    overlap_run(G, r->u, r->beta, r->cond, r->unif, r->P, r->Y, r->Fattr, &r->at, r->m, r->D,
                r->theta, r->Frep, &r->Z, r->fuse, tt);
    t[T_COND] = tt[0]; t[T_SYM] = tt[1]; t[T_ATTR] = tt[2];
    t[T_BUILD] = tt[3]; t[T_CENTERS] = tt[4]; t[T_WALK] = tt[5];
    t0 = now(); compute_gradient(G->n, r->Fattr, r->Frep, r->grad); t[T_GRAD] = now() - t0;
    return now() - start;
  }
#endif
  t0 = now(); compute_conditional(G, r->u, r->beta, r->cond, r->unif); t[T_COND] = now() - t0;
  if (r->fuse) {   /* -fuse: ένα πέρασμα για τα δύο */
    t0 = now(); symmetrize_attract(G, r->cond, r->unif, r->P, r->Y, r->Fattr); t[T_SYM] = now() - t0;
    t[T_ATTR] = 0.0;
  } else {
    t0 = now(); symmetrize(G, r->cond, r->unif, r->P);                 t[T_SYM] = now() - t0;
    t0 = now(); compute_attraction(G, r->P, r->Y, r->Fattr);           t[T_ATTR] = now() - t0;
  }
  const bhtree_t *B;
  if (r->adaptive) {
    t0 = now(); atree_build(&r->at, r->Y, G->n, r->m, r->D); t[T_BUILD] = now() - t0;
    t0 = now(); atree_centers(&r->at);                       t[T_CENTERS] = now() - t0;
    B = &r->at.bh;
  } else {
    t0 = now(); ftree_build(&r->ft, r->Y, G->n, r->L, r->m); t[T_BUILD] = now() - t0;
    t0 = now(); ftree_centers(&r->ft);                       t[T_CENTERS] = now() - t0;
    B = &r->ft.bh;
  }
  t0 = now(); bh_walk(B, r->theta, r->Frep, &r->Z);                    t[T_WALK] = now() - t0;
  t0 = now(); compute_gradient(G->n, r->Fattr, r->Frep, r->grad);      t[T_GRAD] = now() - t0;
  return now() - start;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Ο διάμεσος των x[0..k-1] (αλλάζει τη σειρά του x). Διάμεσος και όχι μέσος όρος:
 * μία εκτέλεση που καθυστέρησε (π.χ. λόγω του λειτουργικού) δεν τον επηρεάζει. */
static double median(double *x, int k) {
  qsort(x, (size_t)k, sizeof *x, cmp_double);
  return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]);
}

int main(int argc, char **argv) {
  const char *base = NULL, *tree = "adaptive", *outdir = NULL;
  int reps = 0, bad = 0, direct = 0, fuse = 0, overlap = 0, noref = 0;
  int L = -1, m = -1, D = 16;
  double theta = -1.0;
  for (int a = 1; a < argc; a++) {
    int has_value = a + 1 < argc;
    if      (!strcmp(argv[a], "-t") && has_value)     reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-tree") && has_value)  tree = argv[++a];
    else if (!strcmp(argv[a], "-L") && has_value)     L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-m") && has_value)     m = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-D") && has_value)     D = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-theta") && has_value) theta = atof(argv[++a]);
    else if (!strcmp(argv[a], "-o") && has_value)     outdir = argv[++a];
    else if (!strcmp(argv[a], "-direct"))             direct = 1;
    else if (!strcmp(argv[a], "-fuse"))               fuse = 1;
    else if (!strcmp(argv[a], "-overlap"))            overlap = 1;
    else if (!strcmp(argv[a], "-noref"))              noref = 1;
    else if (argv[a][0] != '-' && !base)              base = argv[a];
    else bad = 1;
  }
  int adaptive = !strcmp(tree, "adaptive");
  if (!adaptive && strcmp(tree, "fixed")) bad = 1;
#ifndef TSNE_HAVE_OVERLAP   /* το ορίζει το Makefile μόνο για τα Pthreads και το Cilk */
  if (!bad && overlap) {
    fprintf(stderr, "-overlap exists only in the Pthreads and Cilk versions\n");
    return 1;
  }
#endif
  if (!bad && overlap && !adaptive) {
    fprintf(stderr, "-overlap needs the adaptive tree\n");
    return 1;
  }
#ifndef FIXED_TREE   /* το ορίζει το Makefile μόνο για το seq */
  if (!bad && !adaptive) {
    fprintf(stderr, "the fixed tree exists only in the sequential version\n");
    return 1;
  }
#endif
  if (bad || !base || reps < 0 || L == 0 || L > 12 || D < 1 || D > 31) {
    fprintf(stderr, "usage: %s data/<graph> [-t reps] [-tree fixed|adaptive] "
                    "[-L levels (1..12)] [-m points] [-D depth (1..31)] [-theta angle] "
                    "[-direct] [-fuse] [-overlap] [-noref] [-o directory]\n", argv[0]);
    return 1;
  }

  /* ---- Διάβασμα (δεν χρονομετρείται) ---- */
  graph_t W; state_t S; ref_t R = {0};
  if (read_graph(base, &W) || read_state(base, &S) || (!noref && read_ref(base, &R))) return 1;
  if (S.n != W.n || (!noref && R.n != W.n)) { fprintf(stderr, "sizes do not match\n"); return 1; }
  if (W.n > INT32_MAX) { fprintf(stderr, "too many nodes for 32-bit indices\n"); return 1; }

  /* Η δική μας μορφή του γραφήματος: οι ίδιοι πίνακες, με δείκτες 32-bit (γι' αυτό
   * ελέγχθηκε παραπάνω ότι το n χωράει). Οι 64-bit δεν χρειάζονται πια. */
  csr_t G = { W.n, W.nnz, W.colptr, alloc((size_t)W.nnz, sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row); W.row = NULL;
  check_graph(&G);
  if (theta >= 0.0) S.theta = theta;

  /* Προεπιλογές από τις σαρώσεις σε k49_norm_10NN και com-Amazon: κελιά ως 16
   * σημεία αθροίζονται απευθείας, και το πλέγμα του fixed είναι το μικρότερο με
   * 4^L >= n/4 (πιο λεπτό δεν επιταχύνει το walk, και τα quads του κοστίζουν 4^L,
   * όχι n). */
  if (L < 0) { L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < G.n) L++; }
  if (m < 0) m = 16;
  printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g\n", base,
         (long long)G.n, (long long)G.nnz, S.u, S.theta);

  run_t r = { .G = &G, .Y = S.Y0, .u = S.u, .theta = S.theta,
              .adaptive = adaptive, .L = L, .m = m, .D = D, .fuse = fuse, .overlap = overlap };
  r.beta = alloc((size_t)G.n, sizeof(double));
  r.unif = alloc((size_t)G.n, sizeof(double));
  r.cond = alloc((size_t)G.nnz, sizeof(double));
  r.P = alloc((size_t)G.nnz, sizeof(double));
  r.Fattr = alloc(2 * (size_t)G.n, sizeof(double));
  r.Frep = alloc(2 * (size_t)G.n, sizeof(double));
  r.grad = alloc(2 * (size_t)G.n, sizeof(double));

  /* ---- Ο υπολογισμός: μία φορά, ή προθέρμανση και μετά reps φορές ---- */
  double t[NPHASE], *samples = alloc((size_t)(reps > 0 ? reps : 1) * NPHASE, sizeof(double));
  double *totals = alloc((size_t)(reps > 0 ? reps : 1), sizeof(double));
  run_once(&r, t);
  for (int k = 0; k < reps; k++) {
    totals[k] = run_once(&r, t);
    for (int ph = 0; ph < NPHASE; ph++) samples[ph * reps + k] = t[ph];
  }

  /* ---- Έλεγχοι ως προς το ref (με τα αποτελέσματα της τελευταίας εκτέλεσης) ----
   * Με -noref μένουν μόνο οι έλεγχοι που δεν θέλουν ref (άθροισμα και συμμετρία του P). */
  int64_t uniform = 0, uniform_ref = 0;
  for (int64_t i = 0; i < G.n; i++) {
    if (r.beta[i] == 0.0) uniform++;
    if (!noref && R.beta[i] == 0.0) uniform_ref++;
  }
  double sum, asym;
  check_P(&G, r.P, &sum, &asym);
  printf("phase 1 (P)\n");
  if (noref) {
    printf("  uniform rows (beta = 0) : %lld (no reference: -noref)\n", (long long)uniform);
  } else {
    printf("  uniform rows (beta = 0) : %lld (reference: %lld)\n",
           (long long)uniform, (long long)uniform_ref);
    printf("  max |beta - beta_ref|   : %.3e\n", max_abs_diff(r.beta, R.beta, G.n));
  }
  printf("  sum(P) - 1              : %.3e\n", sum - 1.0);
  printf("  max |p_ij - p_ji|       : %.3e\n", asym);
  if (!noref) {
    printf("phase 2 (attraction)\n");
    printf("  max |F - F_ref| / max |F_ref| : %.3e\n", rel_max_err(r.Fattr, R.Fattr, 2 * G.n));
  }

  int64_t nquad = adaptive ? r.at.bh.nquad : r.ft.bh.nquad;
  if (adaptive)
    printf("phases 3-5 (repulsion): adaptive tree, m = %d, D = %d, %lld quads\n",
           m, D, (long long)nquad);
  else
    printf("phases 3-5 (repulsion): fixed tree, L = %d (grid %d x %d), m = %d, %lld quads\n",
           L, 1 << L, 1 << L, m, (long long)nquad);
  double err_F = NAN, err_Z = NAN;
  if (!noref) {
    err_F = rel_max_err(r.Frep, R.Frep, 2 * G.n);
    err_Z = fabs(r.Z - R.Z) / R.Z;
    printf("  max |F - F_ref| / max |F_ref| : %.3e\n", err_F);
    printf("  |Z - Z_ref| / Z_ref           : %.3e\n", err_Z);
  }
  printf("  Z                             : %.10e\n", r.Z);

  double gmax = 0.0;
  for (int64_t k = 0; k < 2 * G.n; k++) if (fabs(r.grad[k]) > gmax) gmax = fabs(r.grad[k]);
  printf("gradient 4 (F_attr - F_rep)\n");
  printf("  max |g|                       : %.6e\n", gmax);

  /* ---- Η ακριβής άπωση O(n^2), για σύγκριση (μόνο αν ζητηθεί) ----
   * Κρατάμε τον καλύτερο από ως 3 χρόνους: κάθε εκτέλεση είναι μεγάλη. */
  double t_direct = 1e300;
  if (direct) {
    double *Fdir = alloc(2 * (size_t)G.n, sizeof *Fdir), Zdir = 0.0;
    for (int k = 0; k < (reps < 1 ? 1 : reps < 3 ? reps : 3); k++) {
      double t0 = now();
      compute_repulsion_direct(r.Y, G.n, Fdir, &Zdir);
      double td = now() - t0;
      if (td < t_direct) t_direct = td;
    }
    printf("exact repulsion, O(n^2)\n");
    if (!noref)
      printf("  exact against the reference   : F %.3e, Z %.3e\n",
             rel_max_err(Fdir, R.Frep, 2 * G.n), fabs(Zdir - R.Z) / R.Z);
    printf("  Barnes-Hut against the exact  : F %.3e, Z %.3e\n",
           rel_max_err(r.Frep, Fdir, 2 * G.n), fabs(r.Z - Zdir) / Zdir);
    free(Fdir);
  }

  if (outdir && save_outputs(outdir, base, G.n, r.beta, r.Fattr, r.Frep, r.Z)) return 1;

  /* ---- Χρόνοι ---- */
  if (reps > 0) {
    double med[NPHASE], mn[NPHASE];
    for (int ph = 0; ph < NPHASE; ph++) {
      double *x = samples + ph * reps;
      mn[ph] = x[0];
      for (int k = 1; k < reps; k++) if (x[k] < mn[ph]) mn[ph] = x[k];
      med[ph] = median(x, reps);
    }
    printf("times over %d runs after a warm-up (ms)   median       min\n", reps);
    if (fuse) printf("  (-fuse: \"P: symmetrize\" includes the attraction)\n");
    if (overlap) printf("  (-overlap: the two branches run at the same time; their phases overlap)\n");
    for (int ph = 0; ph < NPHASE; ph++)
      printf("  %-20s              %10.3f %10.3f\n", PHASE[ph], 1e3 * med[ph], 1e3 * mn[ph]);
    double tot_min = totals[0];
    for (int k = 1; k < reps; k++) if (totals[k] < tot_min) tot_min = totals[k];
    double tot_med = median(totals, reps);
    printf("  %-20s              %10.3f %10.3f\n", "total (wall)", 1e3 * tot_med, 1e3 * tot_min);
    if (direct)
      printf("  exact, O(n^2) (min)                           %10.3f   (%.1f times the "
             "tree's build + centers + walk)\n", 1e3 * t_direct,
             t_direct / (med[T_BUILD] + med[T_CENTERS] + med[T_WALK]));
    /* Μία γραμμή για τα scripts, με τους διάμεσους (scripts/sweep_*.sh). Η τελευταία
     * στήλες: -fuse (1: η έλξη είναι μέσα στη συμμετρικοποίηση), -overlap, και ο συνολικός
     * χρόνος (wall, διάμεσος). */
    printf("csv,%s,%lld,%lld,%s,%d,%d,%d,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4e,%.4e,%d,%d,%.4f\n",
           base, (long long)G.n, (long long)G.nnz, tree, adaptive ? 0 : L, m, adaptive ? D : 0,
           (long long)nquad, 1e3 * med[T_COND], 1e3 * med[T_SYM], 1e3 * med[T_ATTR],
           1e3 * med[T_BUILD], 1e3 * med[T_CENTERS], 1e3 * med[T_WALK], 1e3 * med[T_GRAD],
           err_F, err_Z, fuse, overlap, 1e3 * tot_med);
    /* Και η μέση τιμή του συνολικού χρόνου, σε δική της γραμμή (η «csv» μένει ίδια, γιατί τα
     * scripts παίρνουν τον διάμεσο ως τελευταία στήλη της). Ο διάμεσος λέει πόσο κάνει συνήθως
     * ένα gradient· η μέση τιμή είναι αυτό που πληρώνει ένας πλήρης t-SNE, που επαναλαμβάνει
     * τα βήματα 2-4 ~1000 φορές στην ίδια διεργασία: μετράνε και οι αργές επαναλήψεις (π.χ. στα
     * 16 threads, όπου μια αργή κατάσταση κρατά πολλές επαναλήψεις· NOTES, 28/11). */
    double tot_sum = 0.0;
    for (int k = 0; k < reps; k++) tot_sum += totals[k];
    printf("csvmean,%.4f\n", 1e3 * tot_sum / reps);
  }

  if (adaptive) atree_free(&r.at); else ftree_free(&r.ft);
  free(samples); free(totals); free(r.beta); free(r.unif); free(r.cond); free(r.P);
  free(r.Fattr); free(r.Frep); free(r.grad);
  free(G.idx); free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
