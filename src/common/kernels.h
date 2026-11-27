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
static inline void attraction_add_s(double xi, double yi, const double *Y, int sy, int64_t j,
                                    double pij, double *fx, double *fy) {
  double dx = xi - Y[sy * j];
  double dy = yi - Y[sy * j + 1];
  double a = pij / (1.0 + dx * dx + dy * dy);   /* το στοιχείο a_ij του A */
  *fx += a * dx;
  *fy += a * dy;
}

/* Το Y όπως το δίνει ο driver: x_j, y_j στις θέσεις 2j, 2j+1 (βήμα 2). Το «βήμα» sy της
 * attraction_add_s υπάρχει για τις εγγραφές της συγχώνευσης (fuse_mode, παρακάτω), όπου ο
 * κόμβος j πιάνει 3 ή 4 θέσεις. Το sy είναι πάντα σταθερά στην κλήση και η συνάρτηση inline:
 * ο compiler βγάζει τον ίδιο κώδικα με το Y[2 * j]. */
static inline void attraction_add(double xi, double yi, const double *Y, int64_t j,
                                  double pij, double *fx, double *fy) {
  attraction_add_s(xi, yi, Y, 2, j, pij, fx, fy);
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
 * συμμ. + έλξη στα 15-16 threads ~40 -> ~24 ms (../prototypes/fuse.c). Πότε κερδίζει και
 * πότε όχι: fuse_mode, παρακάτω. Ο P γράφεται κανονικά: τον «υπολογίζουμε» και τον χρειάζεται
 * ο έλεγχος.
 *
 * Ίδιες με τις prow_symmetrize / prow_symmetrize_search, συν την έλξη της γραμμής i
 * στα F[2i], F[2i+1]. Το unif διαβάζεται ως U[su * j] και το Y ως Y[sy * j]: βλ. τις _v. */
static inline void prow_symmetrize_attract_s(const csr_t *G, int64_t i, const double *cond,
                                             const double *U, int su, int64_t *cursor, double scale,
                                             double *P, int nt, const double *Y, int sy, double *F) {
  double pi = U[su * i], xi = Y[sy * i], yi = Y[sy * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = U[su * j];
    if (pji == 0.0) pji = cond[cursor[j]++];
    double p = (pij + pji) * scale;              /* το P[k] */
    store_P(&P[k], p, nt);
    attraction_add_s(xi, yi, Y, sy, j, p, &fx, &fy);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

static inline void prow_symmetrize_search_attract_s(const csr_t *G, int64_t i, const double *cond,
                                                    const double *U, int su, double scale, double *P,
                                                    int nt, const double *Y, int sy, double *F) {
  double pi = U[su * i], xi = Y[sy * i], yi = Y[sy * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = U[su * j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    double p = (pij + pji) * scale;
    store_P(&P[k], p, nt);
    attraction_add_s(xi, yi, Y, sy, j, p, &fx, &fy);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* Οι δύο τρόποι του συγχωνευμένου βρόχου (πάντα με σταθερά βήματα, άρα ο compiler φτιάχνει
 * χωριστό κώδικα για τον καθένα):
 *   S = 0   unif και Y χωριστά, όπως τα έχουμε (unif[j]: βήμα 1, Y: βήμα 2)· δύο άλματα στη
 *           μνήμη ανά γείτονα, σε δύο διαφορετικές γραμμές cache·
 *   S = 3/4 οι «εγγραφές» R (build_rec, παρακάτω): R[S j] = x_j, R[S j + 1] = y_j,
 *           R[S j + 2] = unif[j], ένα άλμα ανά γείτονα (24 bytes· με S = 4 γεμίζονται στα 32,
 *           ώστε καμία να μην πέφτει πάνω σε δύο γραμμές cache των 64). Πρωτότυπο, 27/11.
 * Ίδιες πράξεις, ίδια σειρά: ίδιο P και F bit προς bit με όλους τους τρόπους. */
static inline void prow_symmetrize_attract_v(const csr_t *G, int64_t i, const double *cond,
                                             const double *unif, int64_t *cursor, double scale,
                                             double *P, int nt, const double *Y, double *F,
                                             const double *R, int S) {
  if (S == 3)      prow_symmetrize_attract_s(G, i, cond, R + 2, 3, cursor, scale, P, nt, R, 3, F);
  else if (S == 4) prow_symmetrize_attract_s(G, i, cond, R + 2, 4, cursor, scale, P, nt, R, 4, F);
  else             prow_symmetrize_attract_s(G, i, cond, unif, 1, cursor, scale, P, nt, Y, 2, F);
}

static inline void prow_symmetrize_search_attract_v(const csr_t *G, int64_t i, const double *cond,
                                                    const double *unif, double scale, double *P,
                                                    int nt, const double *Y, double *F,
                                                    const double *R, int S) {
  if (S == 3)      prow_symmetrize_search_attract_s(G, i, cond, R + 2, 3, scale, P, nt, R, 3, F);
  else if (S == 4) prow_symmetrize_search_attract_s(G, i, cond, R + 2, 4, scale, P, nt, R, 4, F);
  else             prow_symmetrize_search_attract_s(G, i, cond, unif, 1, scale, P, nt, Y, 2, F);
}

/* Οι εγγραφές για τους κόμβους lo ... hi-1 (κάθε έκδοση μοιράζει τα κομμάτια στα threads). */
static inline void build_rec(double *R, int S, const double *Y, const double *unif,
                             int64_t lo, int64_t hi) {
  for (int64_t j = lo; j < hi; j++) {
    R[S * j] = Y[2 * j];
    R[S * j + 1] = Y[2 * j + 1];
    R[S * j + 2] = unif[j];
    if (S == 4) R[S * j + 3] = 0.0;
  }
}

/* -fuse: ένα πέρασμα ή δύο; (κανόνας (1), 27/11· η μελέτη: results/timings/
 * fuse_study_2026-11-27_findings.txt). Επιστρέφει FUSE_NO (δύο περάσματα), FUSE_YES (ένα
 * πέρασμα, S = 0), ή 3 / 4 (ένα πέρασμα με εγγραφές, prow_symmetrize_attract_v).
 *
 * Ο κανόνας: συγχώνευση αν τα bytes που διαβάζει ο συγχωνευμένος βρόχος σε τυχαίες θέσεις,
 *   W = 24 n                          (unif[j] και Y[j] για κάθε γείτονα j)
 *     + 8 nnz_nu + 8 n p              (μόνο αν υπάρχουν μη ομοιόμορφες γραμμές: το cond τους,
 *                                      και οι μετρητές, ένας πίνακας n ανά thread)
 * χωράνε σε μέρος c(p) της L3: c = 0,45 με 1-3 threads, 0,60 με 4-7, 0,85 με 8 και πάνω.
 * Το W βγαίνει από τον κώδικα (τι διαβάζει ο βρόχος)· τα c από τυχαία γραφήματα, που δεν έχουν
 * καμία τοπικότητα (η χειρότερη περίπτωση για τη συγχώνευση): με λίγα threads ο βρόχος
 * περιορίζεται από τα άλματα στη μνήμη και η συγχώνευση τα στριμώχνει μαζί· με πολλά από το
 * εύρος ζώνης, που η συγχώνευση το εξοικονομεί (ένα πέρασμα λιγότερο πάνω στα idx και P). Σε
 * 280 μετρήσεις (25 γραφήματα, p = 1-15) δεν διάλεξε ποτέ τον πιο αργό τρόπο πέρα από τον
 * θόρυβο· χάνει κέρδη σε γραφήματα με τοπικότητα (coPapersDBLP στα 1-7 threads).
 *
 * nnz_nu: τα μη μηδενικά των μη ομοιόμορφων γραμμών. p: πόσα threads κάνουν τον βρόχο. L3 από
 * το λειτουργικό (αν δεν το ξέρει: 16 MB, το δικό μας μηχάνημα). TSNE_FUSE=never|always|rec24|
 * rec32 το επιβάλλει από έξω, για τις μετρήσεις. Κόστος της κλήσης: μερικά µs, μία φορά.   */
enum { FUSE_NO = -1, FUSE_YES = 0 };
static inline int fuse_mode(int64_t n, double nnz_nu, int p) {
  const char *f = getenv("TSNE_FUSE");
  if (f && !strcmp(f, "never"))  return FUSE_NO;
  if (f && !strcmp(f, "always")) return FUSE_YES;
  if (f && !strcmp(f, "rec24"))  return 3;
  if (f && !strcmp(f, "rec32"))  return 4;
  long l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
  if (l3 <= 0) l3 = 16L << 20;
  double W = 24.0 * (double)n + (nnz_nu > 0 ? 8.0 * nnz_nu + 8.0 * (double)n * p : 0.0);
  double c = p <= 3 ? 0.45 : p <= 7 ? 0.60 : 0.85;
  return W <= c * (double)l3 ? FUSE_YES : FUSE_NO;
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
