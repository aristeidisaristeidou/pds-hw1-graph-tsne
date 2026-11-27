/* pmatrix.c (Pthreads) -- φάση 1: από τον W στον P. Βλ. src/common/tsne.h.
 * Ο υπολογισμός για μία γραμμή είναι στο kernels.h· εδώ μόνο το μοίρασμα (pool.h, grain.h).
 * Η λογική είναι ίδια με το src/openmp/pmatrix.c, όπου εξηγείται αναλυτικά.
 *
 * Στα Pthreads κάθε βρόχος γίνεται μια συνάρτηση για ΕΝΑ κομμάτι (lo ... hi-1) και μια
 * δομή με ό,τι χρειάζεται (ctx): αυτό που στο OpenMP γράφει ο compiler για εμάς. */
#include "kernels.h"
#include "pool.h"
#include "grain.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Βήμα 1: β και p_{j|i}, κάθε γραμμή μόνη της, δυναμικό μοίρασμα ---- */

typedef struct { const csr_t *G; double u, *beta, *cond, *unif; } cond_t;

static void cond_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  cond_t *a = c;
  for (int64_t i = lo; i < hi; i++) a->beta[i] = prow_conditional(a->G, i, a->u, a->cond, a->unif);
}

void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  team_t *T = team_current();
  PROF_PHASE(T, PH_COND);
  cond_t a = {G, u, beta, cond, unif};
  par_for(T, G->n, rows_grain(G, team_size(T)), cond_chunk, &a, 0);
}

/* ---- Βήμα 2: συμμετρικοποίηση (και, με F != NULL, η έλξη στον ίδιο βρόχο: -fuse) ---- */

typedef struct {
  team_t *T;                         /* η ομάδα που κάνει τη δουλειά (όχι team_current():
                                      * τα μέλη μιας υπο-ομάδας δεν την έχουν τρέχουσα) */
  const csr_t *G;
  const double *cond, *unif, *Y;
  double scale, *P, *F;
  int nb;                            /* μόνο οι μετρητές: πόσα μπλοκ */
  const int64_t *first;              /* μόνο οι μετρητές: τα όρια των nb μπλοκ */
  int64_t *cur;                      /* μόνο οι μετρητές: nb x n */
} sym_t;

/* Δυαδική αναζήτηση: οποιαδήποτε γραμμή σε οποιοδήποτε thread. Οι εγγραφές του P είναι
 * non-temporal, γι' αυτό η par_for καλείται με fence = 1 (ένα sfence ανά thread). */
static void search_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sym_t *a = c;
  for (int64_t i = lo; i < hi; i++) prow_symmetrize_search(a->G, i, a->cond, a->unif, a->scale, a->P, 1);
}

static void search_attract_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sym_t *a = c;
  for (int64_t i = lo; i < hi; i++)
    prow_symmetrize_search_attract(a->G, i, a->cond, a->unif, a->scale, a->P, 1, a->Y, a->F);
}

/* Μετρητές, σε nb μπλοκ συνεχόμενων γραμμών (με περίπου ίσα μη μηδενικά), σε δύο par_for πάνω
 * στα μπλοκ, ένα κομμάτι = ένα μπλοκ:
 *   1. στήσιμο: για τις γραμμές j του μπλοκ b, ο μετρητής κάθε μπλοκ s (η πρώτη θέση της
 *      γραμμής j με στήλη >= first[s]), cur[s][j]·
 *   2. δουλειά: το μπλοκ b, με τη σειρά των γραμμών του, με τους δικούς του μετρητές cur[b].
 * Το 2 θέλει όλους τους μετρητές του 1 (η γραμμή i διαβάζει μετρητές γραμμών j άλλων μπλοκ): το
 * τέλος της πρώτης par_for είναι το barrier. Ως 27/11 ήταν μία δουλειά της ομάδας (team_run) με
 * team_barrier, ακριβώς ένα μπλοκ ανά μέλος: στην επικάλυψη τότε οι βοηθοί της άλλης ομάδας δεν
 * μπορούσαν να πάρουν μπλοκ, και ο κανόνας διάλεγε δυαδική αναζήτηση όταν υπήρχαν βοηθοί (k49 στα
 * 4 threads: συμμετρικοποίηση 3,95 ms έναντι 1,59 με μετρητές· results/timings/
 * overlap_small_p_2026-11-27.txt). Τώρα όποιο thread είναι ελεύθερο παίρνει το επόμενο μπλοκ,
 * μέλος ή βοηθός, και τα αποτελέσματα είναι ίδια (κάθε στοιχείο του P δεν εξαρτάται από το ποιος
 * το υπολογίζει). */
static void cursors_setup_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sym_t *a = c;
  const csr_t *G = a->G;
  const int nb = a->nb;
  const int64_t *first = a->first;
  for (int64_t b = lo; b < hi; b++)
    for (int64_t j = first[b]; j < first[b + 1]; j++) {
      if (a->unif[j] != 0.0) continue;           /* ομοιόμορφη: κανείς δεν τη χρειάζεται */
      int64_t k = G->ptr[j], end = G->ptr[j + 1];
      if (end - k > 4 * nb) {                    /* μακριά γραμμή: nb δυαδικές αναζητήσεις */
        for (int s = 0; s < nb; s++) {
          int64_t h = end;
          while (k < h) {
            int64_t mid = k + (h - k) / 2;
            if (G->idx[mid] < first[s]) k = mid + 1;
            else h = mid;
          }
          a->cur[(size_t)s * G->n + j] = k;
        }
      } else {                                   /* κοντή: ένα πέρασμα */
        for (int s = 0; s < nb; s++) {
          while (k < end && G->idx[k] < first[s]) k++;
          a->cur[(size_t)s * G->n + j] = k;
        }
      }
    }
}

static void cursors_work_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sym_t *a = c;
  const csr_t *G = a->G;
  for (int64_t b = lo; b < hi; b++) {
    int64_t *cursor = a->cur + (size_t)b * G->n;
    if (!a->F)
      for (int64_t i = a->first[b]; i < a->first[b + 1]; i++)
        prow_symmetrize(G, i, a->cond, a->unif, cursor, a->scale, a->P, 1);
    else
      for (int64_t i = a->first[b]; i < a->first[b + 1]; i++)
        prow_symmetrize_attract(G, i, a->cond, a->unif, cursor, a->scale, a->P, 1, a->Y, a->F);
  }
}

static int64_t *CUR;
static size_t CURcap;

/* Για τον κανόνα: πόσες μη ομοιόμορφες γραμμές και πόσοι βαθμοί τους, ανά thread στη θέση
 * του (team_slot), και ο αρχηγός τα προσθέτει. */
static void count_chunk(int64_t lo, int64_t hi, int t, void *c) {
  sym_t *a = c;
  double rows = 0, degrees = 0;
  for (int64_t i = lo; i < hi; i++)
    if (a->unif[i] == 0.0) { rows++; degrees += (double)(a->G->ptr[i + 1] - a->G->ptr[i]); }
  double *s = team_slot(a->T, t);
  s[0] = rows;
  s[1] = degrees;
}

#define CURSOR_MIN_USES 2   /* μετρητές αν 2p <= μέσος βαθμός των μη ομοιόμορφων γραμμών */

/* Με blocking (kernels.h, symblock_*): nb μπλοκ πηγών για το μέτρημα και το μοίρασμα, οι κάδοι
 * ένας ένας για την τοποθέτηση, με par_for (στην επικάλυψη παίρνουν δουλειά και οι βοηθοί). Το
 * τέλος κάθε par_for χωρίζει τα βήματα. Κανονικές εγγραφές του P: χωρίς sfence. */
static symblock_t SB;

typedef struct { const csr_t *G; const double *cond, *unif; double scale, *P; } sb_t;

static void sb_mark(int64_t lo, int64_t hi, int t, void *c) {
  (void)t; (void)c;
  for (int64_t b = lo; b < hi; b++) symblock_mark_bin(&SB, b);
}
static void sb_count(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sb_t *a = c;
  for (int64_t s = lo; s < hi; s++) symblock_count_block(&SB, a->G, a->unif, s);
}
static void sb_scatter(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sb_t *a = c;
  for (int64_t s = lo; s < hi; s++) symblock_scatter_block(&SB, a->G, a->unif, a->cond, s);
}
static void sb_place(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sb_t *a = c;
  for (int64_t b = lo; b < hi; b++) symblock_place_bin(&SB, a->G, a->cond, a->unif, a->scale, a->P, b);
}

static void symmetrize_blocked(team_t *T, const csr_t *G, const double *cond, const double *unif,
                               double *P, int nb, int64_t nnz_nu) {
  symblock_prepare(&SB, G, symblock_bins(G), nb, nnz_nu);
  sb_t a = {G, cond, unif, 1.0 / (2.0 * (double)G->n), P};
  par_for(T, SB.B, 16, sb_mark, &a, 0);
  par_for(T, nb, 1, sb_count, &a, 0);
  symblock_prefix(&SB);
  par_for(T, nb, 1, sb_scatter, &a, 0);
  par_for(T, SB.B, 1, sb_place, &a, 0);
}

static void symmetrize_rows(const csr_t *G, const double *cond, const double *unif, double *P,
                            const double *Y, double *F) {
  team_t *T = team_current();
  int p = team_size(T);
  sym_t a = {T, G, cond, unif, Y, 1.0 / (2.0 * (double)G->n), P, F, 0, NULL, NULL};

  for (int t = 0; t < p; t++) { team_slot(T, t)[0] = 0; team_slot(T, t)[1] = 0; }
  par_static(T, G->n, count_chunk, &a);
  double rows = 0, degrees = 0;
  for (int t = 0; t < p; t++) { rows += team_slot(T, t)[0]; degrees += team_slot(T, t)[1]; }

  /* Ο κανόνας με όσα threads μπορεί να έχει τώρα ο βρόχος (team_reach): στην επικάλυψη, αν ο
   * άλλος κλάδος τελείωσε, και τα δικά του threads, που βοηθούν (και στους μετρητές, αφού γίνονται
   * με par_for). Τόσα και τα μπλοκ. Χωρίς επικάλυψη: team_reach = p. */
  int nb = team_reach(T);

  /* Blocking (kernels.h, symblock_pays), και τότε η έλξη σε χωριστό πέρασμα (βλ. το OpenMP). */
  if (symblock_pays(G, unif, degrees, rows, nb)) {
    symmetrize_blocked(T, G, cond, unif, P, nb, (int64_t)degrees);
    if (F) compute_attraction(G, P, Y, F);
    return;
  }

  /* -fuse: ένα πέρασμα ή δύο (kernels.h, fuse_pays· βλ. το OpenMP), με p = όσα threads μπορεί να
   * έχει ο βρόχος. Με δύο περάσματα: εδώ μόνο ο P, η έλξη στο τέλος. */
  double *Fafter = NULL;
  if (F && !fuse_pays(G, degrees, nb)) { Fafter = F; a.F = F = NULL; }

  int cursors = rows > 0 && degrees >= CURSOR_MIN_USES * (double)nb * rows;
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) cursors = 1;
  if (how && !strcmp(how, "search"))  cursors = 0;

  if (cursors) {
    if ((size_t)nb * (size_t)G->n > CURcap) {
      free(CUR);
      CURcap = (size_t)nb * (size_t)G->n;
      CUR = malloc(CURcap * sizeof *CUR);
      if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
    }
    int64_t first[nb + 1];
    nnz_blocks(G, nb, first);
    a.nb = nb;
    a.first = first;
    a.cur = CUR;
    par_for(T, nb, 1, cursors_setup_chunk, &a, 0);
    par_for(T, nb, 1, cursors_work_chunk, &a, 1);   /* fence: οι εγγραφές του P είναι non-temporal */
  } else {
    par_for(T, G->n, rows_grain(G, p), F ? search_attract_chunk : search_chunk, &a, 1);
  }
  if (Fafter) compute_attraction(G, P, Y, Fafter);
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  PROF_PHASE(team_current(), PH_SYM);
  symmetrize_rows(G, cond, unif, P, NULL, NULL);
}

/* -fuse: ένα πέρασμα ή δύο το αποφασίζει η symmetrize_rows (fuse_pays)· ίδιο αποτέλεσμα. */
void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr) {
  PROF_PHASE(team_current(), PH_SYM);
  symmetrize_rows(G, cond, unif, P, Y, Fattr);
}
