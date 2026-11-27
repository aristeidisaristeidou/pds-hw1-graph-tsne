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
/* Τα μη μηδενικά και το πλήθος των μη ομοιόμορφων γραμμών (για τους κανόνες του kernels.h). */
static double nonuniform_nnz(const csr_t *G, const double *unif, double *rows_nu) {
  double nnz_nu = 0, rows = 0;
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) { nnz_nu += (double)(G->ptr[i + 1] - G->ptr[i]); rows++; }
  *rows_nu = rows;
  return nnz_nu;
}

/* Με blocking (kernels.h, symblock_*): ένα μπλοκ πηγών, οι κάδοι με τη σειρά. Μόνο όταν το λέει η
 * symblock_pays (μεγάλα γραφήματα με βάρη χωρίς τοπικότητα· synth1M_w σειριακά 0,62 του χρόνου). */
static symblock_t SB;

static void symmetrize_blocked(const csr_t *G, const double *cond, const double *unif, double *P,
                               double nnz_nu) {
  symblock_prepare(&SB, G, symblock_bins(G), 1, (int64_t)nnz_nu);
  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t b = 0; b < SB.B; b++) symblock_mark_bin(&SB, b);
  symblock_count_block(&SB, G, unif, 0);
  symblock_prefix(&SB);
  symblock_scatter_block(&SB, G, unif, cond, 0);
  for (int64_t b = 0; b < SB.B; b++) symblock_place_bin(&SB, G, cond, unif, scale, P, b);
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  double rows_nu, nnz_nu = nonuniform_nnz(G, unif, &rows_nu);
  if (symblock_pays(G, unif, nnz_nu, rows_nu, 1)) { symmetrize_blocked(G, cond, unif, P, nnz_nu); return; }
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
  double rows_nu, nnz_nu = nonuniform_nnz(G, unif, &rows_nu);
  /* Με blocking η έλξη σε χωριστό πέρασμα (όπου ο κανόνας του blocking λέει ναι, ο κανόνας της
   * συγχώνευσης λέει όχι σε κάθε p: ../prototypes/symblock_rule_2026-11-27.txt). */
  if (symblock_pays(G, unif, nnz_nu, rows_nu, 1) || !fuse_pays(G, nnz_nu, 1)) {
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
