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
  const int64_t *first;              /* μόνο οι μετρητές: τα όρια των p μπλοκ */
  int64_t *cur;                      /* μόνο οι μετρητές: p x n */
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

/* Μετρητές: το thread t παίρνει το μπλοκ t (συνεχόμενες γραμμές, με τη σειρά τους). Πρώτα
 * ετοιμάζει τους μετρητές των γραμμών j του μπλοκ του για όλα τα μπλοκ, μετά barrier (οι
 * δικοί του μετρητές γράφτηκαν από όλους), μετά η δουλειά. Ίδιο με το OpenMP. */
static void cursors_job(int t, void *c) {
  sym_t *a = c;
  const csr_t *G = a->G;
  int p = team_size(a->T);
  const int64_t *first = a->first;
  for (int64_t j = first[t]; j < first[t + 1]; j++) {
    if (a->unif[j] != 0.0) continue;           /* ομοιόμορφη: κανείς δεν τη χρειάζεται */
    int64_t k = G->ptr[j], end = G->ptr[j + 1];
    if (end - k > 4 * p) {                     /* μακριά γραμμή: p δυαδικές αναζητήσεις */
      for (int s = 0; s < p; s++) {
        int64_t hi = end;
        while (k < hi) {
          int64_t mid = k + (hi - k) / 2;
          if (G->idx[mid] < first[s]) k = mid + 1;
          else hi = mid;
        }
        a->cur[(size_t)s * G->n + j] = k;
      }
    } else {                                   /* κοντή: ένα πέρασμα */
      for (int s = 0; s < p; s++) {
        while (k < end && G->idx[k] < first[s]) k++;
        a->cur[(size_t)s * G->n + j] = k;
      }
    }
  }
  team_barrier(a->T, t);
  int64_t *cursor = a->cur + (size_t)t * G->n;
  if (!a->F)
    for (int64_t i = first[t]; i < first[t + 1]; i++)
      prow_symmetrize(G, i, a->cond, a->unif, cursor, a->scale, a->P, 1);
  else
    for (int64_t i = first[t]; i < first[t + 1]; i++)
      prow_symmetrize_attract(G, i, a->cond, a->unif, cursor, a->scale, a->P, 1, a->Y, a->F);
  _mm_sfence();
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

static void symmetrize_rows(const csr_t *G, const double *cond, const double *unif, double *P,
                            const double *Y, double *F) {
  team_t *T = team_current();
  int p = team_size(T);
  sym_t a = {T, G, cond, unif, Y, 1.0 / (2.0 * (double)G->n), P, F, NULL, NULL};

  for (int t = 0; t < p; t++) { team_slot(T, t)[0] = 0; team_slot(T, t)[1] = 0; }
  par_static(T, G->n, count_chunk, &a);
  double rows = 0, degrees = 0;
  for (int t = 0; t < p; t++) { rows += team_slot(T, t)[0]; degrees += team_slot(T, t)[1]; }

  /* Ο κανόνας με όσα threads μπορεί να έχει τώρα ο βρόχος: στην επικάλυψη, αν ο άλλος κλάδος
   * τελείωσε, βοηθούν και τα threads του, αλλά μόνο σε par_for (δυαδική αναζήτηση), όχι στους
   * μετρητές, που θέλουν ακριβώς ένα μπλοκ ανά μέλος. Χωρίς επικάλυψη: team_reach = p. */
  /* Και: αν υπάρχουν βοηθοί (reach > p), πάντα δυαδική αναζήτηση. Οι μετρητές θα τους έκαναν
   * μόνο τα p μέλη, και οι βοηθοί θα περίμεναν (synth1M_w, 8 threads, kA = 2: reach 8, ο κανόνας
   * διάλεγε μετρητές με 2 threads, και η επικάλυψη έβγαινε 28% πιο αργή, 27/11). */
  int reach = team_reach(T);
  int cursors = reach == p && rows > 0 && degrees >= CURSOR_MIN_USES * (double)p * rows;
  const char *how = getenv("TSNE_SYM");
  if (how && !strcmp(how, "cursors")) cursors = 1;
  if (how && !strcmp(how, "search"))  cursors = 0;

  if (cursors) {
    if ((size_t)p * (size_t)G->n > CURcap) {
      free(CUR);
      CURcap = (size_t)p * (size_t)G->n;
      CUR = malloc(CURcap * sizeof *CUR);
      if (!CUR) { fprintf(stderr, "symmetrize: out of memory\n"); exit(1); }
    }
    int64_t first[p + 1];
    nnz_blocks(G, p, first);
    a.first = first;
    a.cur = CUR;
    team_run(T, cursors_job, &a);
  } else {
    par_for(T, G->n, rows_grain(G, p), F ? search_attract_chunk : search_chunk, &a, 1);
  }
}

void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P) {
  PROF_PHASE(team_current(), PH_SYM);
  symmetrize_rows(G, cond, unif, P, NULL, NULL);
}

/* -fuse: συγχώνευση μόνο αν το λέει ο κανόνας fuse_pays (kernels.h), με p = τα μέλη της
 * ομάδας που κάνει τον βρόχο (στην επικάλυψη: του κλάδου A, χωρίς τους πιθανούς βοηθούς).
 * Αλλιώς οι δύο φάσεις χωριστά, ίδιο αποτέλεσμα. */
void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr) {
  if (!fuse_pays(G->n, team_size(team_current()))) {
    symmetrize(G, cond, unif, P);
    compute_attraction(G, P, Y, Fattr);
    return;
  }
  PROF_PHASE(team_current(), PH_SYM);
  symmetrize_rows(G, cond, unif, P, Y, Fattr);
}
