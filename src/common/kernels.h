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
#include <stdio.h>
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
/* only_nu != NULL: μετρούνται μόνο τα στοιχεία (i, j) με μη ομοιόμορφη γραμμή j (only_nu[j] == 0,
 * δηλαδή το unif): αυτά διαβάζουν τυχαία στον cond (κανόνας του blocking, symblock_pays). */
static inline double locality_sample(const csr_t *G, int64_t w, const double *only_nu) {
  const int64_t n = G->n, groups = 32, len = 32;
  if (n <= len) return 0.0;
  double near = 0, all = 0;
  for (int64_t s = 0; s < groups; s++) {
    int64_t first = (n - len) * s / (groups - 1);
    for (int64_t i = first; i < first + len; i++)
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
        if (only_nu && only_nu[G->idx[k]] != 0.0) continue;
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

static inline double graph_locality(const csr_t *G, int64_t w) { return locality_sample(G, w, NULL); }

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

/* ---- Συμμετρικοποίηση με blocking (27/11 βράδυ) ---------------------------
 * Το πρόβλημα: για κάθε στοιχείο (i, j) με τη γραμμή j μη ομοιόμορφη, η συμμετρικοποίηση διαβάζει
 * το p_{i|j} από τη γραμμή j, σε τυχαίο σημείο του cond (8 nnz bytes). Όταν αυτός δεν χωράει στην
 * cache και το γράφημα δεν έχει τοπικότητα, κάθε στοιχείο περιμένει τη μνήμη: στο synth1M_w (1 εκατ.
 * κόμβοι, βάρη, τυχαίο) η φάση επιταχυνόταν μόνο 1,2-1,3x, ~60% του συνόλου στα 15 threads (synth_2026-11-27).
 *
 * Propagation blocking (Beamer, Asanovic, Patterson, IPDPS 2017): οι τυχαίες αναγνώσεις γίνονται
 * σειριακά περάσματα. Οι γραμμές προορισμού χωρίζονται σε B «κάδους» με ίσα μη μηδενικά.
 *   0. μέτρημα: πόσες τιμές στέλνει κάθε μπλοκ γραμμών-πηγών σε κάθε κάδο (symblock_count_block),
 *      και prefix sum: η θέση κάθε (μπλοκ, κάδου) (symblock_prefix), όπως στο radix sort·
 *   1. μοίρασμα (symblock_scatter_block): για κάθε μη ομοιόμορφη γραμμή j με τη σειρά, η τιμή κάθε
 *      θέσης (j, i), δηλαδή το p_{i|j}, γράφεται στον κάδο της γραμμής i, μαζί με το i·
 *   2. τοποθέτηση (symblock_place_bin): ένας κάδος (λίγες γραμμές, χωράνε στην L2). Οι τιμές φτάνουν
 *      σε κάθε γραμμή i με αύξουσα σειρά j (οι πηγές μοιράστηκαν με τη σειρά), δηλαδή με τη σειρά
 *      των στοιχείων της: ένας μετρητής cur[i] αρκεί. Οι στήλες j με ομοιόμορφη γραμμή δεν
 *      στέλνουν τίποτα (εκεί το unif[j], όπως σήμερα) και ο μετρητής τις προσπερνά.
 * Ίδιες πράξεις με την prow_symmetrize, άρα ο P ίδιος bit προς bit. Κανονικές εγγραφές του P (όχι
 * non-temporal: μέσα σε έναν κάδο γράφονται με τη σειρά των τιμών, όχι των γραμμών).
 * Πρωτότυπο (../prototypes/symblock.c, 27/11): synth1M_w στα 15 threads 336 -> 133 ms.
 *
 * Πότε (symblock_pays): όταν οι τιμές που θα διαβάζονταν τυχαία δεν χωράνε στην L3:
 *     8 nnz_nu (1 - λ_nu) > L3,
 * nnz_nu = τα μη μηδενικά των μη ομοιόμορφων γραμμών, λ_nu = η τοπικότητα (locality_sample) μόνο στα
 * στοιχεία με μη ομοιόμορφη στήλη. Αλλιώς χάνει (περισσότερα bytes): k49 1,1-2,8x, γραφήματα χωρίς
 * βάρη 1,2-3,3x, synthC5h (βαριά περιοχή με τοπικότητα: λ = 0,60 σε όλα, 0,85 στα μη ομοιόμορφα)
 * 1,2-1,4x. Ελέγχθηκε και σε 3 γραφήματα έξω από αυτά που τον έβγαλαν (synthF 200k με βαθμό 32: ναι,
 * 0,40-0,94· synthF βαθμός 8 και synthC1h: όχι, σωστά)· μία αστοχία: synthF βαθμός 16 στο 1 thread
 * +5% (../prototypes/symblock_rule_2026-11-27.txt). Στα τρία δοσμένα γραφήματα: όχι.
 * Κάδοι (symblock_bins): B = 32 nnz / L2, ώστε τα δεδομένα ενός κάδου (P, cond, idx και οι τιμές
 * που φτάνουν, ~32 bytes ανά στοιχείο) να είναι όσο η L2· μέσα στον θόρυβο από τον καλύτερο B σε
 * 4 γραφήματα. TSNE_SYMBLOCK=always|never για μετρήσεις και ελέγχους.
 *
 * Δεύτερος όρος (28/11, μετά από μέτρηση όλου του προγράμματος, results/timings/symblock_2026-11-28*):
 *     p · 64 · rows_nu > L3.
 * Οι μετρητές της συμμετρικοποίησης κρατούν στην cache περίπου μία γραμμή cache (64 bytes) για κάθε
 * μη ομοιόμορφη γραμμή που διαβάζουν, και το κάνει κάθε ένα από τα p μπλοκ. Αν αυτό χωράει στην L3,
 * δεν υπάρχουν αστοχίες να γλιτώσει το blocking: στο σειριακό, synthF 200k βαθμός 32 / 16 (185-200
 * χιλ. γραμμές x 64 B = 11-12 MB) το blocking ήταν +7% / +4% στο σύνολο· στα 4-15 threads (x p) -6
 * έως -42%. (Το πρωτότυπο το έκρυψε: εκεί η σύγκριση στο 1 thread ήταν με τις non-temporal εγγραφές
 * του OpenMP, αργές με 1 thread.) rows_nu = οι μη ομοιόμορφες γραμμές· p = όσα threads κάνουν τον βρόχο. */
static inline int symblock_pays(const csr_t *G, const double *unif, double nnz_nu, double rows_nu, int p) {
  const char *f = getenv("TSNE_SYMBLOCK");
  if (f && !strcmp(f, "always")) return 1;
  if (f && !strcmp(f, "never"))  return 0;
  if (nnz_nu <= 0) return 0;
  long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE), l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
  if (l2 <= 0) l2 = 512L << 10;
  if (l3 <= 0) l3 = 16L << 20;
  if ((double)p * 64.0 * rows_nu <= (double)l3) return 0;      /* οι μετρητές χωράνε στην L3 */
  return 8.0 * nnz_nu * (1.0 - locality_sample(G, l2 / 24, unif)) > (double)l3;
}

static inline int symblock_bins(const csr_t *G) {
  long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (l2 <= 0) l2 = 512L << 10;
  int64_t B = (32 * G->nnz + l2 - 1) / l2;
  return B < 1 ? 1 : B > 65535 ? 65535 : (int)B;     /* bin_of είναι 16-bit */
}

/* Η πρώτη γραμμή i με ptr[i] >= pos (δυαδική αναζήτηση· το ptr μόνο αυξάνει). */
static inline int64_t csr_first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

typedef struct {
  int B, nb;            /* κάδοι, μπλοκ γραμμών-πηγών                                       */
  int64_t *bstart;      /* B + 1: οι γραμμές του κάδου b είναι bstart[b] .. bstart[b+1]-1    */
  uint16_t *bin_of;     /* n: ο κάδος κάθε γραμμής                                          */
  int64_t *first;       /* nb + 1: τα μπλοκ γραμμών-πηγών (ίσα μη μηδενικά)                   */
  int64_t *off;         /* nb x B: πλήθη, μετά από το prefix οι θέσεις εγγραφής               */
  int64_t *istart;      /* B + 1: οι τιμές του κάδου b είναι istart[b] .. istart[b+1]-1      */
  int32_t *dst;         /* οι τιμές: η γραμμή προορισμού i                                   */
  double *val;          /*           και το p_{i|j}                                          */
  int64_t *cur;         /* n: ο μετρητής κάθε γραμμής στην τοποθέτηση                        */
  size_t cap[8];        /* πόσα στοιχεία χωράει κάθε πίνακας (με τη σειρά της prepare)       */
} symblock_t;

/* Ο πίνακας p με χώρο για need στοιχεία· νέος μόνο αν ο παλιός είναι μικρός (τα περιεχόμενα
 * δεν χρειάζονται: ξαναγράφονται σε κάθε εκτέλεση). */
static inline void *symblock_grow(void *p, size_t *cap, size_t need, size_t size) {
  if (need <= *cap) return p;
  free(p);
  p = malloc(need * size);
  if (!p) { fprintf(stderr, "symmetrize (blocking): out of memory\n"); exit(1); }
  *cap = need;
  return p;
}

/* Οι πίνακες (κρατιούνται από εκτέλεση σε εκτέλεση, όπως οι μετρητές) και τα όρια κάδων / μπλοκ. */
static inline void symblock_prepare(symblock_t *S, const csr_t *G, int B, int nb, int64_t nnz_nu) {
  size_t n = (size_t)G->n, items = nnz_nu > 0 ? (size_t)nnz_nu : 1;
  S->bin_of = symblock_grow(S->bin_of, &S->cap[0], n, sizeof *S->bin_of);
  S->cur    = symblock_grow(S->cur,    &S->cap[1], n, sizeof *S->cur);
  S->bstart = symblock_grow(S->bstart, &S->cap[2], (size_t)B + 1, sizeof *S->bstart);
  S->istart = symblock_grow(S->istart, &S->cap[3], (size_t)B + 1, sizeof *S->istart);
  S->first  = symblock_grow(S->first,  &S->cap[4], (size_t)nb + 1, sizeof *S->first);
  S->off    = symblock_grow(S->off,    &S->cap[5], (size_t)nb * B, sizeof *S->off);
  S->dst    = symblock_grow(S->dst,    &S->cap[6], items, sizeof *S->dst);
  S->val    = symblock_grow(S->val,    &S->cap[7], items, sizeof *S->val);
  S->B = B;
  S->nb = nb;
  S->bstart[0] = 0;
  for (int b = 1; b < B; b++) S->bstart[b] = csr_first_row_at(G, G->nnz * b / B);
  S->bstart[B] = G->n;
  S->first[0] = 0;
  for (int s = 1; s < nb; s++) S->first[s] = csr_first_row_at(G, G->nnz * s / nb);
  S->first[nb] = G->n;
}

/* Ο κάδος κάθε γραμμής του κάδου b (ανεξάρτητοι κάδοι: παράλληλα). */
static inline void symblock_mark_bin(symblock_t *S, int64_t b) {
  for (int64_t r = S->bstart[b]; r < S->bstart[b + 1]; r++) S->bin_of[r] = (uint16_t)b;
}

/* 0. Πόσες τιμές στέλνει το μπλοκ πηγών s σε κάθε κάδο (η γραμμή off[s] είναι μόνο του s). */
static inline void symblock_count_block(symblock_t *S, const csr_t *G, const double *unif, int64_t s) {
  int64_t *c = S->off + (size_t)s * S->B;
  memset(c, 0, (size_t)S->B * sizeof *c);
  for (int64_t j = S->first[s]; j < S->first[s + 1]; j++) {
    if (unif[j] != 0.0) continue;                /* ομοιόμορφη: δεν στέλνει (εκεί το unif[j]) */
    for (int64_t q = G->ptr[j]; q < G->ptr[j + 1]; q++) c[S->bin_of[G->idx[q]]]++;
  }
}

/* Prefix sum, κάδος πρώτα και μετά μπλοκ: οι τιμές κάθε κάδου συνεχόμενες, με αύξουσα j (τα μπλοκ
 * είναι διαδοχικά κομμάτια των γραμμών). Σειριακό: B x nb αριθμοί (~1.200 x 16 στο synth1M_w). */
static inline void symblock_prefix(symblock_t *S) {
  int64_t pos = 0;
  for (int b = 0; b < S->B; b++) {
    S->istart[b] = pos;
    for (int s = 0; s < S->nb; s++) {
      int64_t t = S->off[(size_t)s * S->B + b];
      S->off[(size_t)s * S->B + b] = pos;
      pos += t;
    }
  }
  S->istart[S->B] = pos;
}

/* 1. Το μπλοκ πηγών s μοιράζει τις τιμές του στους κάδους (στις θέσεις που του έδωσε το prefix). */
static inline void symblock_scatter_block(symblock_t *S, const csr_t *G, const double *unif,
                                          const double *cond, int64_t s) {
  int64_t *o = S->off + (size_t)s * S->B;
  for (int64_t j = S->first[s]; j < S->first[s + 1]; j++) {
    if (unif[j] != 0.0) continue;
    for (int64_t q = G->ptr[j]; q < G->ptr[j + 1]; q++) {
      int32_t i = G->idx[q];
      int64_t t = o[S->bin_of[i]]++;
      S->dst[t] = i;
      S->val[t] = cond[q];                       /* το p_{i|j}: η θέση (j, i) της γραμμής j */
    }
  }
}

/* 2. Ο κάδος b: γράφει τον P των γραμμών του. Για κάθε τιμή που ήρθε στη γραμμή i: πρώτα οι
 * στήλες της i με ομοιόμορφη γραμμή (unif[j]) ως την επόμενη μη ομοιόμορφη, και εκεί η τιμή· στο
 * τέλος ό,τι έμεινε σε κάθε γραμμή (μόνο στήλες με ομοιόμορφη γραμμή). */
static inline void symblock_place_bin(symblock_t *S, const csr_t *G, const double *cond,
                                      const double *unif, double scale, double *P, int64_t b) {
  for (int64_t r = S->bstart[b]; r < S->bstart[b + 1]; r++) S->cur[r] = G->ptr[r];
  for (int64_t t = S->istart[b]; t < S->istart[b + 1]; t++) {
    int32_t i = S->dst[t];
    double pi = unif[i];
    int64_t q = S->cur[i];
    int32_t j;
    while (unif[j = G->idx[q]] != 0.0) {
      P[q] = ((pi != 0.0 ? pi : cond[q]) + unif[j]) * scale;
      q++;
    }
    P[q] = ((pi != 0.0 ? pi : cond[q]) + S->val[t]) * scale;
    S->cur[i] = q + 1;
  }
  for (int64_t r = S->bstart[b]; r < S->bstart[b + 1]; r++) {
    double pi = unif[r];
    for (int64_t q = S->cur[r]; q < G->ptr[r + 1]; q++)
      P[q] = ((pi != 0.0 ? pi : cond[q]) + unif[G->idx[q]]) * scale;
  }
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
