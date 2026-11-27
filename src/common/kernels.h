/* kernels.h -- ο υπολογισμός για ΜΙΑ γραμμή, ο ίδιος σε όλες τις εκδόσεις.
 *
 * Γιατί static inline μέσα σε header: έτσι ο compiler βάζει το σώμα της
 * συνάρτησης κατευθείαν μέσα στον βρόχο που την καλεί. Όταν ήταν κανονικές
 * συναρτήσεις σε άλλο αρχείο, η κλήση κόστιζε 6-18% της έλξης (μετρημένο),
 * γιατί οι γραμμές είναι κοντές και η κλήση γίνεται για κάθε γραμμή.
 */
#ifndef KERNELS_H
#define KERNELS_H
#include "tsne.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- Φάση 1, βήμα 1 -----------------------------------------------------
 * Γραμμή i: βρίσκει το β_i και τα p_{j|i}. Επιστρέφει το β_i.
 *
 * «Ομοιόμορφη» γραμμή λέμε αυτή όπου όλα τα p_{j|i} είναι ίσα με 1/d_i. Εκεί
 * γράφουμε μόνο έναν αριθμό, unif[i] = 1/d_i, και ΔΕΝ αγγίζουμε το cond: θα
 * γράφαμε d φορές τον ίδιο αριθμό και θα τον ξαναδιαβάζαμε στο βήμα 2, δηλαδή
 * κίνηση μνήμης χωρίς λόγο (com-Amazon, όπου όλες οι γραμμές είναι τέτοιες:
 * P 9,0 -> 6,1 ms). Άρα το cond μιας ομοιόμορφης γραμμής περιέχει σκουπίδια,
 * και όποιος το διαβάζει πρέπει να κοιτάξει πρώτα το unif.
 *
 * Διαβάζει και γράφει μόνο ό,τι ανήκει στη γραμμή i, άρα οι γραμμές μπορούν να
 * γίνουν σε οποιαδήποτε σειρά και από οποιοδήποτε thread.                    */
static inline double prow_conditional(const csr_t *G, int64_t i, double u,
                                      double *cond, double *unif) {
  int64_t start = G->ptr[i];
  int64_t d = G->ptr[i + 1] - start;          /* ο βαθμός του κόμβου i */
  const double *w = G->val + start;           /* τα βάρη της γραμμής i */
  double *c = cond + start;                   /* εδώ πάνε τα p_{j|i} της */
  unif[i] = 0.0;
  if (d == 0) return 0.0;

  /* Δύο λόγοι για να είναι ομοιόμορφη:
   *  - d <= u: ζητάμε perplexity min(u, d) = d, και d «ενεργούς» γείτονες έχει
   *    μόνο η ομοιόμορφη κατανομή·
   *  - όλα τα βάρη ίσα: τότε (w/wmax)^β = 1 για κάθε β, το β δεν αλλάζει τίποτα.
   * Και στις δύο περιπτώσεις δεν χρειάζεται διχοτόμηση. */
  double wmax = w[0], wmin = w[0];
  int uniform = (double)d <= u;
  if (!uniform) {
    for (int64_t k = 1; k < d; k++) {
      if (w[k] > wmax) wmax = w[k];
      if (w[k] < wmin) wmin = w[k];
    }
    uniform = (wmax == wmin);
  }
  if (uniform) {
    unif[i] = 1.0 / (double)d;          /* το cond της γραμμής μένει άγραφο */
    return 0.0;
  }
  return bisect_row(w, d, wmax, log(u), c);
}

/* Γράφει το v στη θέση *a του P. Με nt = 1 η εγγραφή είναι «non-temporal».
 *
 * Κανονικά, για να γράψει ο επεξεργαστής 8 bytes, φέρνει πρώτα από τη μνήμη όλη τη
 * γραμμή cache (64 bytes). Εδώ όμως θα την ξαναγράψουμε ολόκληρη, άρα η ανάγνωση
 * πάει χαμένη. Η movnti (_mm_stream_si64) μαζεύει τις εγγραφές και στέλνει τη γραμμή
 * κατευθείαν στη μνήμη. Στο coPapersDBLP ο P είναι 244 MB και το κέρδος μεγάλο
 * (συμμετρικοποίηση + έλξη με 8 threads: 58 -> 37 ms). Με ένα thread σε μικρό P
 * χάνει, γιατί ο P δεν μένει στην cache για την έλξη· γι' αυτό το σειριακό περνά 0.
 *
 * Όποιος χρησιμοποιεί nt = 1 πρέπει στο τέλος, σε ΚΑΘΕ thread, να καλέσει
 * _mm_sfence(): αλλιώς ένα άλλο thread μπορεί να μη δει ακόμα τις εγγραφές.
 *
 * Το nt είναι πάντα σταθερά (0 ή 1) και η συνάρτηση inline, οπότε ο compiler σβήνει
 * το if: δεν κοστίζει τίποτα. */
static inline void store_P(double *a, double v, int nt) {
  if (nt) {
    long long bits;
    memcpy(&bits, &v, sizeof bits);      /* τα ίδια 8 bytes, ως ακέραιος */
    _mm_stream_si64((long long *)a, bits);
  } else {
    *a = v;
  }
}

/* Η συνεισφορά ενός γείτονα j στην έλξη του σημείου i (xi, yi): προσθέτει στα *fx, *fy
 * το p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j). Τη χρησιμοποιούν και η attraction_row
 * (φάση 2, παρακάτω) και οι prow_symmetrize*_attract, ώστε η πράξη να είναι γραμμένη
 * ΜΙΑ φορά: έτσι οι δύο τρόποι δίνουν το F_attr ίδιο bit προς bit.             */
static inline void attraction_add(double xi, double yi, const double *Y, int64_t j,
                                  double pij, double *fx, double *fy) {
  double dx = xi - Y[2 * j];
  double dy = yi - Y[2 * j + 1];
  double a = pij / (1.0 + dx * dx + dy * dy);   /* το στοιχείο a_ij του A */
  *fx += a * dx;
  *fy += a * dy;
}

/* ---- Φάση 1, βήμα 2 -----------------------------------------------------
 * Γραμμή i: P[k] = (p_{j|i} + p_{i|j}) * scale, με scale = 1/(2n).
 *
 * Το p_{j|i} είναι εύκολο: ανήκει στη γραμμή i (unif[i] ή cond[k]).
 *
 * Το p_{i|j} είναι το δύσκολο: ανήκει στη γραμμή j. Αν η j είναι ομοιόμορφη,
 * είναι 1/d_j = unif[j] και τελειώσαμε. Αλλιώς πρέπει να βρούμε σε ποια θέση
 * της γραμμής j βρίσκεται το i. Το κόλπο είναι ο μετρητής cursor[j]:
 *
 *   Η γραμμή j έχει τους γείτονές της σε αύξουσα σειρά, π.χ. 3, 8, 20. Αν
 *   επισκεφτούμε τις γραμμές i = 0, 1, 2, ... με τη σειρά, ο πρώτος που θα
 *   συναντήσει τον j είναι ο 3, μετά ο 8, μετά ο 20 (ο W είναι συμμετρικός:
 *   ο j έχει γείτονα τον 3 ακριβώς όταν ο 3 έχει γείτονα τον j). Άρα αρκεί
 *   ένας μετρητής ανά γραμμή j που προχωρά κατά ένα σε κάθε συνάντηση: δείχνει
 *   πάντα τη σωστή θέση, χωρίς καμία αναζήτηση.
 *
 * ΠΡΟΣΟΧΗ: δουλεύει μόνο αν οι γραμμές i που μοιράζονται τους ίδιους μετρητές
 * γίνονται με αύξουσα σειρά. Γι' αυτό στις παράλληλες εκδόσεις κάθε thread
 * έχει δικούς του μετρητές και παίρνει ένα συνεχόμενο μπλοκ γραμμών.
 * Γράφει μόνο τις θέσεις της γραμμής i στον P, και προχωρά τα cursor[j].     */
static inline void prow_symmetrize(const csr_t *G, int64_t i, const double *cond,
                                   const double *unif, int64_t *cursor,
                                   double scale, double *P, int nt) {
  double pi = unif[i];
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];       /* p_{j|i} */
    double pji = unif[j];                        /* p_{i|j}, αν η j είναι ομοιόμορφη */
    if (pji == 0.0) pji = cond[cursor[j]++];     /* αλλιώς: η επόμενη θέση της j */
    store_P(&P[k], (pij + pji) * scale, nt);
  }
}

/* Η θέση του i μέσα στη γραμμή j (υπάρχει σίγουρα: ο W είναι συμμετρικός).
 * Δυαδική αναζήτηση: οι δείκτες της γραμμής είναι ταξινομημένοι, άρα κάθε
 * σύγκριση πετά τους μισούς. Κρατάμε πάντα το διάστημα [lo, hi] που περιέχει
 * τη λύση· όταν lo == hi, τη βρήκαμε.                                        */
static inline int64_t find_in_row(const csr_t *G, int64_t j, int64_t i) {
  int64_t lo = G->ptr[j], hi = G->ptr[j + 1] - 1;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->idx[mid] < i) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Γραμμή i, όπως η prow_symmetrize, αλλά το p_{i|j} μιας μη ομοιόμορφης γραμμής
 * j βρίσκεται με δυαδική αναζήτηση αντί για μετρητή. Πιο αργή ανά στοιχείο
 * (O(log d_j) αντί για O(1)), αλλά δεν θέλει ούτε σειρά στις γραμμές ούτε
 * επιπλέον μνήμη: οποιοδήποτε thread παίρνει οποιαδήποτε γραμμή.
 * Γράφει μόνο τις θέσεις της γραμμής i στον P.                               */
static inline void prow_symmetrize_search(const csr_t *G, int64_t i, const double *cond,
                                          const double *unif, double scale, double *P, int nt) {
  double pi = unif[i];
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    store_P(&P[k], (pij + pji) * scale, nt);
  }
}

/* ---- Φάση 1, βήμα 2, μαζί με τη φάση 2 (επιλογή -fuse του driver) --------
 * Η έλξη της γραμμής i θέλει μόνο τη γραμμή i του P (και το Y). Μόλις τη βγάλει η
 * συμμετρικοποίηση, τα p_ij είναι ακόμα σε καταχωρητές· άρα η έλξη γίνεται στον ίδιο
 * βρόχο, και τα idx[k] και P[k] δεν ξαναδιαβάζονται από τη μνήμη σε δεύτερο πέρασμα.
 * Στο coPapersDBLP αυτό είναι ~370 MB λιγότερα, σε φάσεις που περιορίζει η μνήμη:
 * συμμ. + έλξη στα 15-16 threads ~40 -> ~24 ms (../prototypes/fuse.c). Με 1-2 threads
 * σε μικρό βαθμό (com-Amazon) είναι λίγο πιο αργό (+14%), γιατί τότε η μνήμη δεν είναι
 * ο περιορισμός. Ο P γράφεται κανονικά: τον «υπολογίζουμε» και τον χρειάζεται ο έλεγχος.
 *
 * Ίδιες με τις prow_symmetrize / prow_symmetrize_search, συν την έλξη της γραμμής i
 * στα F[2i], F[2i+1].                                                          */
static inline void prow_symmetrize_attract(const csr_t *G, int64_t i, const double *cond,
                                           const double *unif, int64_t *cursor, double scale,
                                           double *P, int nt, const double *Y, double *F) {
  double pi = unif[i], xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[cursor[j]++];
    double p = (pij + pji) * scale;              /* το P[k] */
    store_P(&P[k], p, nt);
    attraction_add(xi, yi, Y, j, p, &fx, &fy);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

static inline void prow_symmetrize_search_attract(const csr_t *G, int64_t i, const double *cond,
                                                  const double *unif, double scale, double *P,
                                                  int nt, const double *Y, double *F) {
  double pi = unif[i], xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    double p = (pij + pji) * scale;
    store_P(&P[k], p, nt);
    attraction_add(xi, yi, Y, j, p, &fx, &fy);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* -fuse: ένα πέρασμα (συμμετρικοποίηση + έλξη μαζί) ή δύο; Κανόνας της 27/11, από τρεις μελέτες
 * (results/timings/fuse_study_2026-11-27_findings.txt: 480 μετρήσεις, 22 γραφήματα, p = 1-15).
 *
 * Τι αποφασίζει: ο συγχωνευμένος βρόχος διαβάζει, για κάθε γείτονα j, σε τυχαίες θέσεις το unif[j]
 * και το Y[j] (και, στις μη ομοιόμορφες γραμμές, το cond της j και τον μετρητή της) ταυτόχρονα.
 * Αν αυτά χωράνε στην cache, κερδίζει (γλιτώνει ένα πέρασμα πάνω στα idx και P)· αν όχι, χάνει.
 *   W = 24 n                             unif[j] + Y[j]: 8 + 16 bytes ανά κόμβο
 *     + 8 nnz_nu + 8 n p                 μόνο αν υπάρχουν μη ομοιόμορφες γραμμές: το cond τους
 *                                        (nnz_nu = τα μη μηδενικά τους) και οι μετρητές (n ανά thread)
 * Συγχώνευση αν  W (1 - λ) <= c(p) L3,  όπου:
 *   c(p) = 0,45 + 0,40 (p - 1) / (NCPU - 1), το πολύ 0,85. Με λίγα threads ο βρόχος περιορίζεται από
 *          τα άλματα στη μνήμη και αντέχει λίγα (0,45 της L3)· με όλα τα CPU από το εύρος ζώνης, που
 *          η συγχώνευση εξοικονομεί (0,85). Ρυθμισμένο σε τυχαία γραφήματα, που δεν έχουν καμία
 *          τοπικότητα, δηλαδή στη χειρότερη περίπτωση: σε κάθε άλλο γράφημα ίδιου μεγέθους η
 *          συγχώνευση πάει μόνο καλύτερα.
 *   λ    = η τοπικότητα πάνω από την τύχη (graph_locality): τι μέρος των γειτόνων έχει «κοντινό»
 *          αριθμό, |i - j| <= w, με w = όσοι κόμβοι χωράνε στην L2 (L2 / 24 bytes), μείον όσο θα
 *          είχε από τύχη ένα τυχαίο γράφημα, (2w + 1) / n. Τέτοιοι γείτονες βρίσκονται ήδη στην
 *          cache από τις προηγούμενες γραμμές, άρα δεν πιάνουν χώρο. coPapersDBLP: 0,67 - 0,08 = 0,59
 *          (13 MB «μετρούν» για 5,3)· το ίδιο γράφημα με τυχαία αρίθμηση: 0.
 * Στις 480 μετρήσεις: μέση απόσταση από τον καλύτερο τρόπο 1,8% (ο κανόνας ως 27/11 το πρωί: 5,6%)·
 * πιο αργός από τα δύο περάσματα πέρα από τον θόρυβο 1 φορά (+12%, σημείο πάνω στο όριο: σε άλλη
 * μέτρηση -4%)· ο παλιός 27 φορές, ως +43%. Αφήνει κέρδη (ως -25%) σε γραφήματα με βάρη όπου οι μη
 * ομοιόμορφες γραμμές είναι λίγες: εκεί ο όρος των μετρητών είναι αυστηρός, αλλά μια πιο «ακριβής»
 * μέτρηση (μόνο οι μετρητές των μη ομοιόμορφων γραμμών) συγχώνευε και έχανε 9 φορές, ως +23%.
 *
 * L2, L3 και NCPU από το λειτουργικό (αν δεν τα ξέρει: 512 KB, 16 MB, 16, το δικό μας μηχάνημα).
 * Οι σταθερές 0,45 και 0,85 μετρήθηκαν σε αυτό το μηχάνημα. TSNE_FUSE=always|never το επιβάλλει
 * από έξω, για τις μετρήσεις. */

/* Η τοπικότητα πάνω από την τύχη, από δείγμα: 32 ομάδες των 32 συνεχόμενων γραμμών, ομοιόμορφα
 * σε όλο το γράφημα (στα 22 γραφήματα της μελέτης: ίδια με την τιμή όλου του γραφήματος).
 * Κόστος: ~1.000 γραμμές, π.χ. ~57.000 συγκρίσεις στο coPapersDBLP (~0,05 ms). */
static inline double graph_locality(const csr_t *G, int64_t w) {
  const int64_t n = G->n, groups = 32, len = 32;
  if (n <= len) return 0.0;
  double near = 0, all = 0;
  for (int64_t s = 0; s < groups; s++) {
    int64_t first = (n - len) * s / (groups - 1);
    for (int64_t i = first; i < first + len; i++)
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
        int64_t d = G->idx[k] - i;
        near += (d >= -w && d <= w);
        all++;
      }
  }
  double chance = (double)(2 * w + 1) / (double)n;
  if (all == 0 || chance >= 1.0) return 0.0;
  double l = near / all - chance;
  return l > 0 ? l : 0.0;
}

/* nnz_nu: τα μη μηδενικά των μη ομοιόμορφων γραμμών (το μετρά ήδη η symmetrize κάθε έκδοσης)·
 * p: πόσα threads κάνουν τον βρόχο. */
static inline int fuse_pays(const csr_t *G, double nnz_nu, int p) {
  const char *f = getenv("TSNE_FUSE");
  if (f && !strcmp(f, "always")) return 1;
  if (f && !strcmp(f, "never"))  return 0;
  long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE), l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
  long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  if (l2 <= 0) l2 = 512L << 10;
  if (l3 <= 0) l3 = 16L << 20;
  if (ncpu < 2) ncpu = 16;
  double n = (double)G->n;
  double W = 24.0 * n + (nnz_nu > 0 ? 8.0 * nnz_nu + 8.0 * n * p : 0.0);
  double c = 0.45 + 0.40 * (double)(p - 1) / (double)(ncpu - 1);
  if (c > 0.85) c = 0.85;
  double limit = c * (double)l3;
  if (W <= limit) return 1;                 /* χωράει και χωρίς τοπικότητα: χωρίς δείγμα */
  return W * (1.0 - graph_locality(G, l2 / 24)) <= limit;
}

/* ---- Φάση 2 -------------------------------------------------------------
 * Γραμμή i: F_i = άθροισμα στους γείτονες j του
 *                 p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j)
 *
 * Είναι μία γραμμή του γινομένου αραιού x πυκνού. Τα P[k] και idx[k] διαβάζονται
 * με τη σειρά (ο επεξεργαστής τα φέρνει από πριν)· το Y[2*j] όμως είναι ένα
 * άλμα στη μνήμη για κάθε γείτονα. Γι' αυτό η φάση περιορίζεται από τη μνήμη,
 * και το κόστος μιας γραμμής είναι ανάλογο του βαθμού της.
 *
 * Κάθε ακμή υπολογίζεται δύο φορές (μία από κάθε άκρο). Θα μπορούσε μία, αλλά
 * τότε η γραμμή i θα έγραφε και στο F_j, και δύο threads θα συγκρούονταν.
 * Έτσι όπως είναι, γράφει μόνο F[2*i] και F[2*i+1].                          */
static inline void attraction_row(const csr_t *G, const double *P, const double *Y,
                                  int64_t i, double *F) {
  double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;   /* τοπικές μεταβλητές: μένουν σε καταχωρητές */
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++)
    attraction_add(xi, yi, Y, G->idx[k], P[k], &fx, &fy);
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

#endif
