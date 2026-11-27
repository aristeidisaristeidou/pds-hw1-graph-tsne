/* pmatrix.c (OpenCilk) -- φάση 1: από τον W στον P. Βλ. src/common/tsne.h.
 * Ο υπολογισμός για μία γραμμή είναι στο kernels.h· εδώ μόνο το μοίρασμα (grain.h).
 * Η λογική είναι ίδια με το src/openmp/pmatrix.c, όπου εξηγείται αναλυτικά. */
#include "kernels.h"
#include "grain.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Τα δεδομένα των βρόχων αυτού του αρχείου, για τις συναρτήσεις ανά κομμάτι: κάθε βρόχος
 * του κλάδου A τρέχει μέσω της capped_for (grain.h), που με -overlap αφήνει το πολύ kA
 * workers ταυτόχρονα· χωρίς -overlap είναι ένα κανονικό cilk_for πάνω στα κομμάτια. */
typedef struct {
  const csr_t *G;
  double u, *beta, *cond, *unif;
  const double *cc, *cu;           /* cond, unif μόνο για ανάγνωση (συμμετρικοποίηση) */
  double scale, *P;
  const double *Y;
  double *F;                       /* -fuse: και η έλξη στο ίδιο πέρασμα (αλλιώς NULL) */
  int64_t g;                       /* γραμμές ανά κομμάτι */
  int p;                           /* μπλοκ των μετρητών */
  const int64_t *first;            /* τα όρια των μπλοκ (p + 1) */
} rows_t;

/* Βήμα 1: γραμμές ανεξάρτητες, με πολύ διαφορετικό κόστος (βήματα διχοτόμησης x
 * βαθμός): ακριβώς η περίπτωση όπου βοηθά το work stealing. */
static void cond_chunk(int64_t c, void *ctx) {
  rows_t *a = ctx;
  int64_t lo, hi;
  chunk_rows(c, a->g, a->G->n, &lo, &hi);
  for (int64_t i = lo; i < hi; i++) a->beta[i] = prow_conditional(a->G, i, a->u, a->cond, a->unif);
}

void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  rows_t a = {.G = G, .u = u, .beta = beta, .cond = cond, .unif = unif, .g = rows_grain(G)};
  capped_for(num_chunks(G->n, a.g), cond_chunk, &a);
}

/* Βήμα 2, με δυαδική αναζήτηση: οποιαδήποτε γραμμή σε οποιονδήποτε worker.
 *
 * Οι εγγραφές του P είναι non-temporal (store_P, kernels.h) και θέλουν _mm_sfence()
 * από τον worker που τις έκανε. Δεν ξέρουμε ποιος worker θα πάρει ποιο κομμάτι, γι'
 * αυτό το sfence μπαίνει στο τέλος ΚΑΘΕ κομματιού (grain.h). */
static void search_chunk(int64_t c, void *ctx) {
  rows_t *a = ctx;
  int64_t lo, hi;
  chunk_rows(c, a->g, a->G->n, &lo, &hi);
  if (!a->F)
    for (int64_t i = lo; i < hi; i++) prow_symmetrize_search(a->G, i, a->cc, a->cu, a->scale, a->P, 1);
  else
    for (int64_t i = lo; i < hi; i++)
      prow_symmetrize_search_attract(a->G, i, a->cc, a->cu, a->scale, a->P, 1, a->Y, a->F);
  _mm_sfence();
}

static void symmetrize_search(const csr_t *G, const double *cond, const double *unif,
                              double scale, double *P, const double *Y, double *F) {
  rows_t a = {.G = G, .cc = cond, .cu = unif, .scale = scale, .P = P, .Y = Y, .F = F,
              .g = rows_grain(G)};
  capped_for(num_chunks(G->n, a.g), search_chunk, &a);
}

/* Βήμα 2, με μετρητές. Οι μετρητές θέλουν συνεχόμενες γραμμές με αύξουσα σειρά, άρα
 * ΜΠΛΟΚ και όχι κομμάτια που κλέβονται ένα-ένα: p μπλοκ, καθένα με τους δικούς του
 * μετρητές. Οι μετρητές ανήκουν στο μπλοκ και όχι σε κάποιον worker, οπότε δεν μας
 * νοιάζει ποιος worker θα πάρει ποιο μπλοκ.
 *
 * Στο OpenMP ανάμεσα στην προετοιμασία και στη δουλειά υπήρχε barrier. Εδώ είναι δύο
 * διαδοχικά cilk_for: το δεύτερο αρχίζει μόνο όταν τελειώσει όλο το πρώτο.
 *
 * Με F != NULL (επιλογή -fuse) κάθε γραμμή κάνει και την έλξη της (βλ. το OpenMP).
 *
 * Με -overlap τα p μπλοκ τα παίρνουν kA σκέλη (capped_for)· μένουν p μπλοκ (όχι kA), ώστε όταν
 * τελειώσει ο κλάδος R να υπάρχουν μπλοκ για τους workers που θα βοηθήσουν. */
static int64_t *CUR;          /* p x n: οι μετρητές του μπλοκ b αρχίζουν στο b*n */
static size_t CURcap;

/* Προετοιμασία του μπλοκ b: για κάθε μη ομοιόμορφη γραμμή j του, και για κάθε μπλοκ s, το
 * πρώτο στοιχείο της j με δείκτη >= first[s] (εξήγηση με παράδειγμα στο OpenMP). */
static void cursors_setup_block(int64_t b, void *ctx) {
  rows_t *a = ctx;
  const csr_t *G = a->G;
  const int64_t n = G->n, *first = a->first;
  const int p = a->p;
  for (int64_t j = first[b]; j < first[b + 1]; j++) {
    if (a->cu[j] != 0.0) continue;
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

/* Η δουλειά του μπλοκ b: οι γραμμές του με τη σειρά. */
static void cursors_work_block(int64_t b, void *ctx) {
  rows_t *a = ctx;
  int64_t *cursor = CUR + (size_t)b * a->G->n;
  if (!a->F)
    for (int64_t i = a->first[b]; i < a->first[b + 1]; i++)
      prow_symmetrize(a->G, i, a->cc, a->cu, cursor, a->scale, a->P, 1);
  else
    for (int64_t i = a->first[b]; i < a->first[b + 1]; i++)
      prow_symmetrize_attract(a->G, i, a->cc, a->cu, cursor, a->scale, a->P, 1, a->Y, a->F);
  _mm_sfence();
}

static void symmetrize_cursors(const csr_t *G, const double *cond, const double *unif,
                               double scale, double *P, int p, const double *Y, double *F) {
  int64_t n = G->n;
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
  }
  int64_t first[p + 1];
  nnz_blocks(G, p, first);
  rows_t a = {.G = G, .cc = cond, .cu = unif, .scale = scale, .P = P, .Y = Y, .F = F, .p = p,
              .first = first};
  /* Δύο διαδοχικοί βρόχοι: ο δεύτερος αρχίζει μόνο όταν τελειώσει όλος ο πρώτος (στο OpenMP
   * ανάμεσά τους υπήρχε barrier). */
  capped_for(p, cursors_setup_block, &a);
  capped_for(p, cursors_work_block, &a);
}

/* Η επιλογή, όπως στο OpenMP: μετρητές αν κάθε μετρητής χρησιμοποιείται κατά μέσο όρο
 * τουλάχιστον 2 φορές, δηλαδή αν 2p <= μέσος βαθμός των μη ομοιόμορφων γραμμών.
 * Εδώ p = ο αριθμός των workers. TSNE_SYM=cursors|search το επιβάλλει. */
#define CURSOR_MIN_USES 2

/* Με blocking (kernels.h, symblock_*): p μπλοκ πηγών για το μέτρημα και το μοίρασμα, οι κάδοι ένας
 * ένας για την τοποθέτηση· όλα μέσω της capped_for (με -overlap: το πολύ kA workers, όλοι όταν
 * τελειώσει ο κλάδος του δέντρου). Δύο διαδοχικοί βρόχοι: ο δεύτερος αρχίζει όταν τελειώσει όλος
 * ο πρώτος. */
static symblock_t SB;

typedef struct { const csr_t *G; const double *cond, *unif; double scale, *P; } sb_t;

static void sb_mark(int64_t b, void *ctx) { (void)ctx; symblock_mark_bin(&SB, b); }
static void sb_count(int64_t s, void *ctx) {
  sb_t *a = ctx;
  symblock_count_block(&SB, a->G, a->unif, s);
}
static void sb_scatter(int64_t s, void *ctx) {
  sb_t *a = ctx;
  symblock_scatter_block(&SB, a->G, a->unif, a->cond, s);
}
static void sb_place(int64_t b, void *ctx) {
  sb_t *a = ctx;
  symblock_place_bin(&SB, a->G, a->cond, a->unif, a->scale, a->P, b);
}

static void symmetrize_blocked(const csr_t *G, const double *cond, const double *unif, double *P,
                               int p, int64_t nnz_nu) {
  symblock_prepare(&SB, G, symblock_bins(G), p, nnz_nu);
  sb_t a = {G, cond, unif, 1.0 / (2.0 * (double)G->n), P};
  capped_for(SB.B, sb_mark, &a);
  capped_for(p, sb_count, &a);
  symblock_prefix(&SB);
  capped_for(p, sb_scatter, &a);
  capped_for(SB.B, sb_place, &a);
}

static void symmetrize_rows(const csr_t *G, const double *cond, const double *unif, double *P,
                            const double *Y, double *F) {
  double scale = 1.0 / (2.0 * (double)G->n);
  int p = (int)__cilkrts_get_nworkers();

  /* Οι μη ομοιόμορφες γραμμές και το σύνολο των βαθμών τους. Δύο απλά αθροίσματα: ένα
   * σειριακό πέρασμα πάνω στο unif (n doubles) κοστίζει πολύ λιγότερο από τη φάση. */
  int64_t rows = 0, degrees = 0;
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) { rows++; degrees += G->ptr[i + 1] - G->ptr[i]; }

  /* Blocking (kernels.h, symblock_pays), και τότε η έλξη σε χωριστό πέρασμα (βλ. το OpenMP). */
  if (symblock_pays(G, unif, (double)degrees, (double)rows, p)) {
    symmetrize_blocked(G, cond, unif, P, p, degrees);
    if (F) compute_attraction(G, P, Y, F);
    return;
  }

  /* -fuse: ένα πέρασμα ή δύο (kernels.h, fuse_pays· βλ. το OpenMP). */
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
