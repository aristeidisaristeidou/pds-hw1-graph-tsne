/* pmatrix.c (OpenCilk) -- φάση 1: από τον W στον P. Βλ. src/common/tsne.h.
 * Ο υπολογισμός για μία γραμμή είναι στο kernels.h· εδώ μόνο το μοίρασμα (grain.h).
 * Η λογική είναι ίδια με το src/openmp/pmatrix.c, όπου εξηγείται αναλυτικά. */
#include "kernels.h"
#include "grain.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Βήμα 1: γραμμές ανεξάρτητες, με πολύ διαφορετικό κόστος (βήματα διχοτόμησης x
 * βαθμός): ακριβώς η περίπτωση όπου βοηθά το work stealing. */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  int64_t n = G->n, g = rows_grain(G);
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < num_chunks(n, g); c++) {
    int64_t lo, hi;
    chunk_rows(c, g, n, &lo, &hi);
    for (int64_t i = lo; i < hi; i++) beta[i] = prow_conditional(G, i, u, cond, unif);
  }
}

/* Βήμα 2, με δυαδική αναζήτηση: οποιαδήποτε γραμμή σε οποιονδήποτε worker.
 *
 * Οι εγγραφές του P είναι non-temporal (store_P, kernels.h) και θέλουν _mm_sfence()
 * από τον worker που τις έκανε. Δεν ξέρουμε ποιος worker θα πάρει ποιο κομμάτι, γι'
 * αυτό το sfence μπαίνει στο τέλος ΚΑΘΕ κομματιού (grain.h). */
static void symmetrize_search(const csr_t *G, const double *cond, const double *unif,
                              double scale, double *P, const double *Y, double *F,
                              const double *R, int S) {
  int64_t n = G->n, g = rows_grain(G);
  #pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < num_chunks(n, g); c++) {
    int64_t lo, hi;
    chunk_rows(c, g, n, &lo, &hi);
    if (!F)
      for (int64_t i = lo; i < hi; i++) prow_symmetrize_search(G, i, cond, unif, scale, P, 1);
    else
      for (int64_t i = lo; i < hi; i++)
        prow_symmetrize_search_attract_v(G, i, cond, unif, scale, P, 1, Y, F, R, S);
    _mm_sfence();
  }
}

/* Βήμα 2, με μετρητές. Οι μετρητές θέλουν συνεχόμενες γραμμές με αύξουσα σειρά, άρα
 * ΜΠΛΟΚ και όχι κομμάτια που κλέβονται ένα-ένα: p μπλοκ, καθένα με τους δικούς του
 * μετρητές. Οι μετρητές ανήκουν στο μπλοκ και όχι σε κάποιον worker, οπότε δεν μας
 * νοιάζει ποιος worker θα πάρει ποιο μπλοκ.
 *
 * Στο OpenMP ανάμεσα στην προετοιμασία και στη δουλειά υπήρχε barrier. Εδώ είναι δύο
 * διαδοχικά cilk_for: το δεύτερο αρχίζει μόνο όταν τελειώσει όλο το πρώτο.
 *
 * Με F != NULL (επιλογή -fuse) κάθε γραμμή κάνει και την έλξη της (βλ. το OpenMP). */
static int64_t *CUR;          /* p x n: οι μετρητές του μπλοκ b αρχίζουν στο b*n */
static size_t CURcap;

static void symmetrize_cursors(const csr_t *G, const double *cond, const double *unif,
                               double scale, double *P, int p, const double *Y, double *F,
                               const double *R, int S) {
  int64_t n = G->n;
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  }
  int64_t first[p + 1];
  nnz_blocks(G, p, first);

  /* Προετοιμασία: για κάθε μη ομοιόμορφη γραμμή j του μπλοκ b, και για κάθε μπλοκ s,
   * το πρώτο στοιχείο της j με δείκτη >= first[s] (εξήγηση με παράδειγμα στο OpenMP). */
  #pragma cilk grainsize 1
  cilk_for (int b = 0; b < p; b++) {
    for (int64_t j = first[b]; j < first[b + 1]; j++) {
      if (unif[j] != 0.0) continue;
      int64_t k = G->ptr[j], end = G->ptr[j + 1];
      if (end - k > 4 * p) {                     /* μακριά γραμμή: δυαδικές αναζητήσεις */
        for (int s = 0; s < p; s++) {
          int64_t hi = end;
          while (k < hi) {
            int64_t mid = k + (hi - k) / 2;
            if (G->idx[mid] < first[s]) k = mid + 1;
            else hi = mid;
          }
          CUR[(size_t)s * n + j] = k;
        }
      } else {                                    /* κοντή: ένα πέρασμα */
        for (int s = 0; s < p; s++) {
          while (k < end && G->idx[k] < first[s]) k++;
          CUR[(size_t)s * n + j] = k;
        }
      }
    }
  }
  /* Η δουλειά: κάθε μπλοκ με τη σειρά των γραμμών του. */
  #pragma cilk grainsize 1
  cilk_for (int b = 0; b < p; b++) {
    int64_t *cursor = CUR + (size_t)b * n;
    if (!F)
      for (int64_t i = first[b]; i < first[b + 1]; i++)
        prow_symmetrize(G, i, cond, unif, cursor, scale, P, 1);
    else
      for (int64_t i = first[b]; i < first[b + 1]; i++)
        prow_symmetrize_attract_v(G, i, cond, unif, cursor, scale, P, 1, Y, F, R, S);
    _mm_sfence();
  }
}

/* Η επιλογή, όπως στο OpenMP: μετρητές αν κάθε μετρητής χρησιμοποιείται κατά μέσο όρο
 * τουλάχιστον 2 φορές, δηλαδή αν 2p <= μέσος βαθμός των μη ομοιόμορφων γραμμών.
 * Εδώ p = ο αριθμός των workers. TSNE_SYM=cursors|search το επιβάλλει. */
#define CURSOR_MIN_USES 2

static double *REC;           /* οι εγγραφές {x, y, unif} της συγχώνευσης (kernels.h, build_rec) */
static size_t RECcap;

static void symmetrize_rows(const csr_t *G, const double *cond, const double *unif, double *P,
                            const double *Y, double *F) {
  double scale = 1.0 / (2.0 * (double)G->n);
  int p = (int)__cilkrts_get_nworkers();

  /* Οι μη ομοιόμορφες γραμμές και το σύνολο των βαθμών τους. Δύο απλά αθροίσματα: ένα
   * σειριακό πέρασμα πάνω στο unif (n doubles) κοστίζει πολύ λιγότερο από τη φάση. */
  int64_t rows = 0, degrees = 0;
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) { rows++; degrees += G->ptr[i + 1] - G->ptr[i]; }

  /* -fuse: ένα πέρασμα ή δύο, και με ποια μορφή (kernels.h, fuse_mode· βλ. το OpenMP). */
  double *Fafter = NULL;
  int S = 0;
  if (F) {
    S = fuse_mode(G->n, (double)degrees, p);
    if (S == FUSE_NO) { Fafter = F; F = NULL; S = 0; }
  }
  if (S > 0) {
    if ((size_t)S * (size_t)G->n > RECcap) {
      free(REC);
      RECcap = (size_t)S * (size_t)G->n;
      REC = malloc(RECcap * sizeof *REC);
      if (!REC) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
    }
    int64_t n = G->n;
    #pragma cilk grainsize 1
    cilk_for (int64_t b = 0; b < p; b++) build_rec(REC, S, Y, unif, n * b / p, n * (b + 1) / p);
  }

  int cursors = rows > 0 && degrees >= CURSOR_MIN_USES * p * rows;
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) cursors = 1;
  if (how && !strcmp(how, "search"))  cursors = 0;

  if (cursors) symmetrize_cursors(G, cond, unif, scale, P, p, Y, F, REC, S);
  else         symmetrize_search(G, cond, unif, scale, P, Y, F, REC, S);
  if (Fafter) compute_attraction(G, P, Y, Fafter);
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  symmetrize_rows(G, cond, unif, P, NULL, NULL);
}

/* -fuse: ένα πέρασμα ή δύο το αποφασίζει η symmetrize_rows (fuse_mode)· ίδιο αποτέλεσμα. */
void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr) {
  symmetrize_rows(G, cond, unif, P, Y, Fattr);
}
