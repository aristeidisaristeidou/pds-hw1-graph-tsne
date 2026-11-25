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
  if (split_by_nnz()) {
    #pragma omp parallel
    {
      int64_t lo, hi;
      nnz_block(G, omp_get_thread_num(), omp_get_num_threads(), &lo, &hi);
      for (int64_t i = lo; i < hi; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
    }
  } else {
    #pragma omp parallel for schedule(runtime)
    for (int64_t i = 0; i < G->n; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
  }
}

/* Βήμα 2, με δύο τρόπους (διαλέγει το TSNE_SYM· δίνουν τον ίδιο P):
 *
 *   search  (προεπιλογή)  το p_{i|j} μιας μη ομοιόμορφης γραμμής j με δυαδική
 *                         αναζήτηση μέσα της. Οποιαδήποτε γραμμή σε οποιοδήποτε
 *                         thread, χωρίς επιπλέον μνήμη.
 *   cursors               η σειριακή μέθοδος: ο cursor[j] προχωρά μέσα στη γραμμή
 *                         j όσο έρχονται με αύξουσα σειρά οι γραμμές i που τον
 *                         συναντούν.
 *
 * Πώς γίνονται παράλληλοι οι μετρητές: κάθε thread παίρνει ΕΝΑ ΣΥΝΕΧΟΜΕΝΟ μπλοκ
 * γραμμών, οπότε μέσα στο μπλοκ του η σειρά είναι αύξουσα. Ο μετρητής του για τη
 * γραμμή j δεν πρέπει όμως να ξεκινά από την αρχή της j, αλλά από το πρώτο
 * στοιχείο της που πέφτει μέσα στο μπλοκ του: τα προηγούμενα ανήκουν σε γραμμές
 * άλλων threads. Παράδειγμα: γραμμή j με γείτονες 3, 8, 20, 35 και μπλοκ 0-9, 10-29,
 * 30-39. Οι αρχικές θέσεις είναι 0 (το 3), 2 (το 20) και 3 (το 35). Χρειάζονται
 * δηλαδή n μετρητές ΑΝΑ thread, και ένα βήμα προετοιμασίας που τους βρίσκει.
 *
 * Χωρίς βάρη όλες οι γραμμές είναι ομοιόμορφες: διαβάζεται μόνο το unif, δεν
 * γίνεται καμία αναζήτηση και δεν κινείται κανένας μετρητής. */
static int64_t *CUR;          /* μετρητές: threads x n (του thread t αρχίζουν στο t*n) */
static size_t CURcap;         /* για πόσους έχει δεσμευτεί μνήμη */

static void symmetrize_cursors(const csr_t *G, const double *cond, const double *unif,
                               double scale, double *P) {
  int64_t n = G->n;
  int p = omp_get_max_threads();
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  }
  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    int64_t lo, hi;
    nnz_block(G, t, p, &lo, &hi);
    /* Προετοιμασία: ο ιδιοκτήτης της γραμμής j βρίσκει, για κάθε μπλοκ s, το πρώτο
     * στοιχείο της j που δείχνει μέσα στο s, με ένα πέρασμα (η j είναι
     * ταξινομημένη, άρα τα μπλοκ έρχονται με τη σειρά).
     *
     * ΓΝΩΣΤΟ ΠΡΟΒΛΗΜΑ (βρέθηκε 2026-11-25, περιμένει απόφαση): η nnz_block καλείται
     * εδώ ως p φορές για ΚΑΘΕ γραμμή και κάνει κάθε φορά δύο αναζητήσεις στο ptr.
     * Τα όρια των μπλοκ είναι ίδια για όλες τις γραμμές και πρέπει να υπολογίζονται
     * μία φορά, πριν από τον βρόχο (k49, 8 threads: 3,3 -> 1,3 ms). */
    for (int64_t j = lo; j < hi; j++) {
      if (unif[j] != 0.0) continue;              /* ομοιόμορφη: δεν θα τη χρειαστεί κανείς */
      int s = 0;
      int64_t blo, bhi;
      nnz_block(G, s, p, &blo, &bhi);
      for (int64_t k = G->ptr[j]; k < G->ptr[j + 1]; k++)
        while (s < p && G->idx[k] >= blo) {
          CUR[(size_t)s * n + j] = k;
          if (++s < p) nnz_block(G, s, p, &blo, &bhi);
        }
      /* Μπλοκ στα οποία η j δεν έχει κανέναν γείτονα: ο μετρητής στο τέλος της. */
      while (s < p) CUR[(size_t)s++ * n + j] = G->ptr[j + 1];
    }
    /* Φράγμα: οι μετρητές ΜΟΥ γράφτηκαν από ΟΛΑ τα threads (καθένα για τις δικές
     * του γραμμές j), άρα πρέπει να έχουν τελειώσει όλα πριν τους χρησιμοποιήσω. */
    #pragma omp barrier
    int64_t *cursor = CUR + (size_t)t * n;
    for (int64_t i = lo; i < hi; i++)
      prow_symmetrize(G, i, cond, unif, cursor, scale, P);
  }
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  double scale = 1.0 / (2.0 * (double)G->n);
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) {
    symmetrize_cursors(G, cond, unif, scale, P);
  } else if (split_by_nnz()) {
    #pragma omp parallel
    {
      int64_t lo, hi;
      nnz_block(G, omp_get_thread_num(), omp_get_num_threads(), &lo, &hi);
      for (int64_t i = lo; i < hi; i++) prow_symmetrize_search(G, i, cond, unif, scale, P);
    }
  } else {
    #pragma omp parallel for schedule(runtime)
    for (int64_t i = 0; i < G->n; i++) prow_symmetrize_search(G, i, cond, unif, scale, P);
  }
}
