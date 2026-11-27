/* pmatrix.c (OpenMP) -- φάση 1: από τον W στον P. Βλ. src/common/tsne.h.
 * Ο υπολογισμός για μία γραμμή είναι στο kernels.h· εδώ μόνο το πώς μοιράζονται οι
 * γραμμές στα threads (split.h). */
#include "kernels.h"
#include "split.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Βήμα 1: οι γραμμές είναι ανεξάρτητες (καθεμία γράφει μόνο τα δικά της beta,
 * unif, cond). Με βάρη όμως κοστίζουν πολύ διαφορετικά: βήματα διχοτόμησης (2 έως
 * 22) x βαθμός. Ούτε τα μη μηδενικά δεν αρκούν για να προβλέψουμε το κόστος, γι'
 * αυτό εδώ κερδίζει το dynamic. */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  rows_schedule(G);
  #pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < G->n; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
}

/* Βήμα 2: για κάθε (i, j) χρειαζόμαστε και το p_{i|j}, που ανήκει στη γραμμή j.
 * Δύο τρόποι να βρεθεί (δίνουν ακριβώς τον ίδιο P):
 *
 *   δυαδική αναζήτηση  του i μέσα στη γραμμή j. Οποιαδήποτε γραμμή σε οποιοδήποτε
 *                      thread, χωρίς επιπλέον μνήμη· αλλά μια αναζήτηση ανά στοιχείο.
 *   μετρητές           η σειριακή μέθοδος (prow_symmetrize, kernels.h): ο cursor[j]
 *                      προχωρά μέσα στη γραμμή j, χωρίς αναζήτηση· αλλά κάθε thread
 *                      θέλει δικούς του μετρητές και προετοιμασία.
 *
 * Ποιος είναι ταχύτερος εξαρτάται και από τα threads και από το γράφημα: βλ. τη
 * symmetrize, στο τέλος. Χωρίς βάρη όλες οι γραμμές είναι ομοιόμορφες και δεν
 * χρειάζεται τίποτα από τα δύο.
 *
 * Με F != NULL (επιλογή -fuse, symmetrize_attract) κάθε γραμμή κάνει και την έλξη της,
 * στον ίδιο βρόχο (kernels.h). Το if είναι ΕΞΩ από τον βρόχο: ο κανονικός βρόχος μένει
 * ακριβώς όπως ήταν. */

static void symmetrize_search(const csr_t *G, const double *cond, const double *unif,
                              double scale, double *P, const double *Y, double *F) {
  #pragma omp parallel
  {
    if (!F) {
      #pragma omp for schedule(runtime) nowait
      for (int64_t i = 0; i < G->n; i++) prow_symmetrize_search(G, i, cond, unif, scale, P, 1);
    } else {
      #pragma omp for schedule(runtime) nowait
      for (int64_t i = 0; i < G->n; i++)
        prow_symmetrize_search_attract(G, i, cond, unif, scale, P, 1, Y, F);
    }
    _mm_sfence();          /* κάθε thread, πριν το φράγμα στο τέλος του τμήματος (store_P) */
  }
}

/* Μετρητές με p threads. Κάθε thread παίρνει ΕΝΑ ΣΥΝΕΧΟΜΕΝΟ μπλοκ γραμμών, οπότε μέσα
 * στο μπλοκ του η σειρά είναι αύξουσα, όπως τη θέλουν οι μετρητές. Ο μετρητής του για
 * τη γραμμή j δεν πρέπει όμως να ξεκινά από την αρχή της j, αλλά από το πρώτο στοιχείο
 * της που πέφτει μέσα στο μπλοκ του: τα προηγούμενα ανήκουν σε γραμμές άλλων threads.
 * Παράδειγμα: γραμμή j με γείτονες 3, 8, 20, 35 και μπλοκ 0-9, 10-29, 30-39. Οι αρχικές
 * θέσεις είναι 0 (το 3), 2 (το 20) και 3 (το 35). */
static int64_t *CUR;          /* threads x n: οι μετρητές του thread t αρχίζουν στο t*n */
static size_t CURcap;         /* για πόσους έχει δεσμευτεί μνήμη */

static void symmetrize_cursors(const csr_t *G, const double *cond, const double *unif,
                               double scale, double *P, int p, const double *Y, double *F) {
  int64_t n = G->n;
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  }
  /* Τα όρια των μπλοκ, ΜΙΑ φορά. (Σε παλιότερη μορφή υπολογίζονταν ξανά για κάθε
   * γραμμή, και η προετοιμασία κόστιζε περισσότερο από την ίδια τη δουλειά.) */
  int64_t first[p + 1];
  nnz_blocks(G, p, first);

  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    /* Προετοιμασία: ο ιδιοκτήτης της γραμμής j βρίσκει, για κάθε μπλοκ s, το πρώτο
     * στοιχείο της j με δείκτη >= first[s]. */
    for (int64_t j = first[t]; j < first[t + 1]; j++) {
      if (unif[j] != 0.0) continue;              /* ομοιόμορφη: κανείς δεν τη χρειάζεται */
      int64_t k = G->ptr[j], end = G->ptr[j + 1];
      if (end - k > 4 * p) {
        /* Μακριά γραμμή: p δυαδικές αναζητήσεις, η καθεμία αρχίζει εκεί που
         * τελείωσε η προηγούμενη. */
        for (int s = 0; s < p; s++) {
          int64_t hi = end;
          while (k < hi) {
            int64_t mid = k + (hi - k) / 2;
            if (G->idx[mid] < first[s]) k = mid + 1;
            else hi = mid;
          }
          CUR[(size_t)s * n + j] = k;
        }
      } else {
        /* Κοντή γραμμή: ένα πέρασμα (είναι ταξινομημένη, τα μπλοκ έρχονται με τη
         * σειρά). Μπλοκ χωρίς κανέναν γείτονα της j: μετρητής στην επόμενη θέση. */
        for (int s = 0; s < p; s++) {
          while (k < end && G->idx[k] < first[s]) k++;
          CUR[(size_t)s * n + j] = k;
        }
      }
    }
    /* Φράγμα: οι μετρητές ΜΟΥ γράφτηκαν από ΟΛΑ τα threads (καθένα για τις δικές
     * του γραμμές j), άρα πρέπει να έχουν τελειώσει όλα πριν τους χρησιμοποιήσω. */
    #pragma omp barrier
    int64_t *cursor = CUR + (size_t)t * n;
    if (!F)
      for (int64_t i = first[t]; i < first[t + 1]; i++)
        prow_symmetrize(G, i, cond, unif, cursor, scale, P, 1);
    else
      for (int64_t i = first[t]; i < first[t + 1]; i++)
        prow_symmetrize_attract(G, i, cond, unif, cursor, scale, P, 1, Y, F);
    _mm_sfence();
  }
}

/* Πόσες φορές, κατά μέσο όρο, πρέπει να χρησιμοποιηθεί ένας μετρητής για να αξίζει η
 * προετοιμασία του. Μετρημένο (../prototypes/sym_rule.c, δέκα γραφήματα με βάρη). */
#define CURSOR_MIN_USES 2

/* Η επιλογή ανάμεσα στους δύο τρόπους.
 *
 * Κάθε thread έχει έναν μετρητή για κάθε μη ομοιόμορφη γραμμή j, και τον χρησιμοποιεί
 * μία φορά για κάθε γείτονα της j μέσα στο μπλοκ του. Η j έχει βαθμό d_j, μοιρασμένο σε
 * p μπλοκ, άρα κάθε μετρητής χρησιμοποιείται κατά μέσο όρο (μέσος βαθμός) / p φορές. Με
 * πολλά threads και μικρό βαθμό οι περισσότεροι μετρητές ετοιμάζονται για μία μόνο
 * χρήση ή και καμία, και τότε η απευθείας αναζήτηση είναι φθηνότερη. Γι' αυτό το όριο
 * δεν είναι ένας σταθερός αριθμός threads: εξαρτάται από τον βαθμό.
 *
 * TSNE_SYM=cursors|search το επιβάλλει από έξω, για τις μετρήσεις.
 * Y, F: όπως παραπάνω (NULL: μόνο ο P). */
/* Με blocking (kernels.h, symblock_*): p μπλοκ πηγών (ένα ανά thread) για το μέτρημα και το
 * μοίρασμα, οι κάδοι δυναμικά (ένας κάδος κάθε φορά) για την τοποθέτηση. Τα barriers στο τέλος
 * κάθε omp for χωρίζουν τα βήματα. */
static symblock_t SB;

static void symmetrize_blocked(const csr_t *G, const double *cond, const double *unif, double *P,
                               int p, int64_t nnz_nu) {
  symblock_prepare(&SB, G, symblock_bins(G), p, nnz_nu);
  const int64_t B = SB.B;
  const double scale = 1.0 / (2.0 * (double)G->n);
  #pragma omp parallel num_threads(p)
  {
    #pragma omp for schedule(static)
    for (int64_t b = 0; b < B; b++) symblock_mark_bin(&SB, b);
    #pragma omp for schedule(static, 1)
    for (int64_t s = 0; s < p; s++) symblock_count_block(&SB, G, unif, s);
    #pragma omp single
    symblock_prefix(&SB);
    #pragma omp for schedule(static, 1)
    for (int64_t s = 0; s < p; s++) symblock_scatter_block(&SB, G, unif, cond, s);
    #pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < B; b++) symblock_place_bin(&SB, G, cond, unif, scale, P, b);
  }
}

static void symmetrize_rows(const csr_t *G, const double *cond, const double *unif, double *P,
                            const double *Y, double *F) {
  rows_schedule(G);
  double scale = 1.0 / (2.0 * (double)G->n);
  int p = omp_get_max_threads();

  /* Οι μη ομοιόμορφες γραμμές και το σύνολο των βαθμών τους. */
  int64_t rows = 0, degrees = 0;
  #pragma omp parallel for schedule(static) reduction(+:rows, degrees)
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) { rows++; degrees += G->ptr[i + 1] - G->ptr[i]; }

  /* Blocking (kernels.h, symblock_pays), και τότε η έλξη σε χωριστό πέρασμα (εκεί ο κανόνας της
   * συγχώνευσης λέει όχι σε κάθε p). */
  if (symblock_pays(G, unif, (double)degrees, (double)rows, p)) {
    symmetrize_blocked(G, cond, unif, P, p, degrees);
    if (F) compute_attraction(G, P, Y, F);
    return;
  }

  /* -fuse (F != NULL): ένα πέρασμα ή δύο (kernels.h, fuse_pays· degrees = τα μη μηδενικά των μη
   * ομοιόμορφων γραμμών). Με δύο: εδώ μόνο ο P (F = NULL), και η έλξη στο τέλος. */
  double *Fafter = NULL;
  if (F && !fuse_pays(G, (double)degrees, p)) { Fafter = F; F = NULL; }

  int cursors = rows > 0 && degrees >= CURSOR_MIN_USES * p * rows;
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) cursors = 1;
  if (how && !strcmp(how, "search"))  cursors = 0;

  if (cursors) symmetrize_cursors(G, cond, unif, scale, P, p, Y, F);
  else         symmetrize_search(G, cond, unif, scale, P, Y, F);
  if (Fafter) compute_attraction(G, P, Y, Fafter);
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  symmetrize_rows(G, cond, unif, P, NULL, NULL);
}

/* -fuse: ένα πέρασμα ή δύο το αποφασίζει η symmetrize_rows (fuse_pays)· ίδιο αποτέλεσμα. */
void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr) {
  symmetrize_rows(G, cond, unif, P, Y, Fattr);
}
