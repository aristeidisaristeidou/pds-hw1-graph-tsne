/* pmatrix.c (σειριακό) -- φάση 1: από τον W στον P. Βλ. src/common/tsne.h και
 * kernels.h (ο υπολογισμός για μία γραμμή). */
#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Βήμα 1: κάθε γραμμή μόνη της (το β_i με διχοτόμηση, μετά τα p_{j|i}). */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  for (int64_t i = 0; i < G->n; i++)
    beta[i] = prow_conditional(G, i, u, cond, unif);
}

/* Βήμα 2: συμμετρικοποίηση, με ένα πέρασμα πάνω στα μη μηδενικά. Ο cursor[j]
 * ξεκινά στο πρώτο στοιχείο της γραμμής j και προχωρά κατά ένα κάθε φορά που μια
 * γραμμή i συναντά τον j. Οι γραμμές ΠΡΕΠΕΙ να γίνουν με αύξουσα σειρά (η
 * εξήγηση είναι στην prow_symmetrize). Η εναλλακτική, δυαδική αναζήτηση για κάθε
 * στοιχείο, ήταν περίπου 10 φορές πιο αργή. */
void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  if (!cursor) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  /* Οι αρχικές θέσεις είναι ακριβώς οι αρχές των γραμμών, δηλαδή το ptr. Το
   * αντιγράφουμε γιατί οι μετρητές θα αλλάξουν. */
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);

  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t i = 0; i < G->n; i++)
    prow_symmetrize(G, i, cond, unif, cursor, scale, P, 0);   /* 0: κανονικές εγγραφές */

  free(cursor);
}

/* Το ίδιο, μαζί με την έλξη κάθε γραμμής στον ίδιο βρόχο (επιλογή -fuse, kernels.h). Αν θα
 * γίνει σε ένα πέρασμα ή σε δύο το αποφασίζει η fuse_pays (kernels.h), με p = 1. Ίδιο αποτέλεσμα. */

void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr) {
  double nnz_nu = 0;          /* τα μη μηδενικά των μη ομοιόμορφων γραμμών */
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) nnz_nu += (double)(G->ptr[i + 1] - G->ptr[i]);
  if (!fuse_pays(G, nnz_nu, 1)) {
    symmetrize(G, cond, unif, P);
    compute_attraction(G, P, Y, Fattr);
    return;
  }
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  if (!cursor) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);

  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t i = 0; i < G->n; i++)
    prow_symmetrize_attract(G, i, cond, unif, cursor, scale, P, 0, Y, Fattr);

  free(cursor);
}
