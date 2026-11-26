/* tree_adaptive.c (OpenCilk) -- φάσεις 3-4 με το adaptive quadtree.
 * Το ίδιο δέντρο με το σειριακό (src/seq/tree_adaptive.c, εκεί η ιδέα) και το OpenMP
 * (src/openmp/tree_adaptive.c, εκεί εξηγείται αναλυτικά το παράλληλο radix sort και η
 * κατασκευή επίπεδο προς επίπεδο). Εδώ σχολιάζεται μόνο τι αλλάζει στο Cilk.
 *
 * Η μεγάλη διαφορά: στο Cilk δεν υπάρχει «το thread t». Όπου το OpenMP είχε κάτι ανά
 * thread (ιστόγραμμα, κομμάτι πίνακα), εδώ έχουμε κάτι ανά ΜΠΛΟΚ, και ένα cilk_for πάνω
 * στα μπλοκ. Ποιος worker θα πάρει ποιο μπλοκ δεν μας ενδιαφέρει. Ο αριθμός των μπλοκ
 * είναι υπερπαράμετρος (radix_blocks παρακάτω).
 */
#include "bh.h"
#include "grain.h"
#include "radix.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)
#define PAR_MIN    256      /* επίπεδο με λιγότερα quads: σειριακά */

static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

/* Πόσα μπλοκ για το radix sort: (TSNE_BLOCKS) x workers, προεπιλογή 1 x workers.
 * Περισσότερα μπλοκ: αν ένας worker καθυστερήσει, οι άλλοι παίρνουν τα μπλοκ που δεν
 * έχει αρχίσει. Λιγότερα: μικρότερο σειριακό prefix sum (μπλοκ x 2048 θέσεις). Το
 * καλύτερο θα το βρει η σάρωση. */
static int radix_blocks(void) {
  const char *s = getenv("TSNE_BLOCKS");
  int f = s ? atoi(s) : 1;
  return (f > 0 ? f : 1) * (int)__cilkrts_get_nworkers();
}

/* Το τετράγωνο των σημείων: κάθε μπλοκ βρίσκει τα δικά του min/max, μετά ένα σειριακό
 * πέρασμα πάνω στα μπλοκ (λίγα) βρίσκει τα συνολικά. */
static void par_bounding_square(const double *Y, int64_t n, double *x0, double *y0, double *side) {
  int nb = (int)__cilkrts_get_nworkers();
  double mm[nb][4];                            /* xmin, xmax, ymin, ymax ανά μπλοκ */
  #pragma cilk grainsize 1
  cilk_for (int b = 0; b < nb; b++) {
    int64_t lo = n * b / nb, hi = n * (b + 1) / nb;
    double xmin = Y[2 * lo], xmax = xmin, ymin = Y[2 * lo + 1], ymax = ymin;
    for (int64_t i = lo; i < hi; i++) {
      double x = Y[2 * i], y = Y[2 * i + 1];
      if (x < xmin) xmin = x;
      if (x > xmax) xmax = x;
      if (y < ymin) ymin = y;
      if (y > ymax) ymax = y;
    }
    mm[b][0] = xmin; mm[b][1] = xmax; mm[b][2] = ymin; mm[b][3] = ymax;
  }
  double xmin = mm[0][0], xmax = mm[0][1], ymin = mm[0][2], ymax = mm[0][3];
  for (int b = 1; b < nb; b++) {
    if (mm[b][0] < xmin) xmin = mm[b][0];
    if (mm[b][1] > xmax) xmax = mm[b][1];
    if (mm[b][2] < ymin) ymin = mm[b][2];
    if (mm[b][3] > ymax) ymax = mm[b][3];
  }
  double s = fmax(xmax - xmin, ymax - ymin);
  *x0 = xmin; *y0 = ymin;
  *side = s > 0.0 ? s : 1.0;
}

/* Radix sort με nb μπλοκ. Σε κάθε πέρασμα: (α) cilk_for: κάθε μπλοκ μετρά τα κλειδιά του
 * στο δικό του ιστόγραμμα· (β) οι αρχικές θέσεις, για κάθε ψηφίο πρώτα το μπλοκ 0, μετά το
 * 1, ... (ευσταθές, ίδιο αποτέλεσμα με το σειριακό), παράλληλα: δύο cilk_for πάνω σε nb
 * κομμάτια των ψηφίων (radix.h), με ένα σειριακό prefix πάνω στα nb σύνολα ανάμεσα· πριν
 * ήταν όλο σειριακό (~0,55 ms ανά εκτέλεση στο k49 με 15-16 threads, στα Pthreads)·
 * (γ) cilk_for: κάθε μπλοκ μετακινεί τα κλειδιά του. Το τέλος κάθε cilk_for είναι το
 * «φράγμα» του OpenMP. */
static int radix_sort(atree_t *T, int64_t n, int keybits, int nb) {
  int passes = (keybits + RADIX_BITS - 1) / RADIX_BITS;
  for (int pass = 0; pass < passes; pass++) {
    int shift = pass * RADIX_BITS, src = pass & 1;
    const uint64_t *k = T->kbuf[src];
    const int32_t *id = T->ibuf[src];
    uint64_t *k2 = T->kbuf[1 - src];
    int32_t *id2 = T->ibuf[1 - src];
    #pragma cilk grainsize 1
    cilk_for (int b = 0; b < nb; b++) {
      int64_t *h = T->hist + (size_t)b * RADIX;
      memset(h, 0, RADIX * sizeof *h);
      for (int64_t i = n * b / nb; i < n * (b + 1) / nb; i++) h[(k[i] >> shift) & (RADIX - 1)]++;
    }
    int64_t *tot = T->hist + (size_t)nb * RADIX;   /* ανά ψηφίο (radix.h) */
    int64_t *rs = tot + RADIX;                     /* ανά κομμάτι ψηφίων: πόσα κλειδιά */
    #pragma cilk grainsize 1
    cilk_for (int r = 0; r < nb; r++)
      rs[r] = radix_digit_totals(T->hist, nb, RADIX, RADIX * r / nb, RADIX * (r + 1) / nb, tot);
    int64_t sum = 0;                               /* rs: από πόσα σε «από πού αρχίζει» */
    for (int r = 0; r < nb; r++) { int64_t v = rs[r]; rs[r] = sum; sum += v; }
    #pragma cilk grainsize 1
    cilk_for (int r = 0; r < nb; r++)
      radix_digit_offsets(T->hist, nb, RADIX, RADIX * r / nb, RADIX * (r + 1) / nb, rs[r], tot);
    #pragma cilk grainsize 1
    cilk_for (int b = 0; b < nb; b++) {
      int64_t *h = T->hist + (size_t)b * RADIX;
      for (int64_t i = n * b / nb; i < n * (b + 1) / nb; i++) {
        int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++;
        k2[q] = k[i];
        id2[q] = id[i];
      }
    }
  }
  return passes & 1;
}

static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Γεμίζει το quad `at` (εξήγηση στο OpenMP). */
static void fill_quad(atree_t *T, int64_t at, int32_t lo, int32_t count, int level) {
  bhquad_t *Q = &T->bh.quad[at];
  int shift = 2 * (T->D - level);
  int32_t cut[5];
  cut[0] = lo; cut[4] = lo + count;
  for (int q = 1; q < 4; q++) cut[q] = first_with_digit(T->key, cut[q - 1], cut[4], shift, (uint64_t)q);
  Q->level = level;
  for (int c = 0; c < 4; c++) {
    Q->start[c] = cut[c];
    Q->count[c] = cut[c + 1] - cut[c];
  }
}

/* Τα δύο βήματα ανά quad της κατασκευής, ως συναρτήσεις: έτσι ο ίδιος κώδικας τρέχει
 * είτε σε cilk_for (μεγάλο επίπεδο) είτε σε απλό for (μικρό επίπεδο). */
static inline int32_t splits_of(const bhquad_t *Q, int m, int D) {
  int32_t s = 0;
  for (int c = 0; c < 4; c++) s += (Q->count[c] > m && Q->level < D);
  return s;
}
static inline void make_children(atree_t *T, int64_t k, int64_t j) {
  bhquad_t *Q = &T->bh.quad[k];
  for (int c = 0; c < 4; c++) {
    if (Q->count[c] > T->m && Q->level < T->D) {
      Q->next[c] = (int32_t)j;
      fill_quad(T, j, Q->start[c], Q->count[c], Q->level + 1);
      j++;
    } else {
      Q->next[c] = -1;
    }
  }
}

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
  int nb = radix_blocks();
  if (!B->xs) {
    B->xs = xmalloc((size_t)(n + 4) * sizeof *B->xs);
    B->ys = xmalloc((size_t)(n + 4) * sizeof *B->ys);
    for (int b = 0; b < 2; b++) {
      T->kbuf[b] = xmalloc((size_t)n * sizeof *T->kbuf[b]);
      T->ibuf[b] = xmalloc((size_t)n * sizeof *T->ibuf[b]);
    }
    T->capacity = 1024;
    B->quad = xmalloc((size_t)T->capacity * sizeof *B->quad);
  }
  if (T->hist_threads < nb) {                  /* εδώ: για πόσα ΜΠΛΟΚ υπάρχει ιστόγραμμα */
    free(T->hist);
    T->hist = xmalloc((size_t)(nb + 2) * RADIX * sizeof *T->hist);   /* +2: radix.h */
    T->hist_threads = nb;
  }
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Κλειδιά, ταξινόμηση, σημεία στη νέα σειρά. Ίσο κόστος ανά σημείο, άρα απλό
   *    cilk_for με το grainsize που διαλέγει το Cilk. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  cilk_for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T, n, 2 * D, nb);
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  cilk_for (int64_t q = 0; q < n; q++) {
    int64_t i = B->perm[q];
    B->xs[q] = Y[2 * i];
    B->ys[q] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. Τα quads επίπεδο προς επίπεδο: (α) πόσα νέα quads ανά quad, (β) prefix sum, (γ)
   *    γέμισμα σε γνωστές θέσεις. */
  B->nquad = 0;
  T->nlev = 0;
  if (B->root_leaf) return;
  fill_quad(T, 0, 0, (int32_t)n, 1);
  int64_t lo = 0, hi = 1;
  T->lev[0] = 0;
  while (lo < hi) {
    int64_t len = hi - lo;
    if (len > T->split_cap) {
      free(T->split);
      T->split_cap = 2 * len;
      T->split = xmalloc((size_t)T->split_cap * sizeof *T->split);
    }
    if (len >= PAR_MIN) {
      cilk_for (int64_t k = lo; k < hi; k++) T->split[k - lo] = splits_of(&B->quad[k], m, D);
    } else {
      for (int64_t k = lo; k < hi; k++) T->split[k - lo] = splits_of(&B->quad[k], m, D);
    }
    int64_t total = 0;
    for (int64_t k = 0; k < len; k++) {
      int32_t v = T->split[k];
      T->split[k] = (int32_t)total;
      total += v;
    }
    if (hi + total > T->capacity) {            /* μεγαλώνει ΠΡΙΝ γράψουν οι workers */
      while (hi + total > T->capacity) T->capacity *= 2;
      bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
      memcpy(q, B->quad, (size_t)hi * sizeof *q);
      free(B->quad);
      B->quad = q;
    }
    if (len >= PAR_MIN) {
      cilk_for (int64_t k = lo; k < hi; k++) make_children(T, k, hi + T->split[k - lo]);
    } else {
      for (int64_t k = lo; k < hi; k++) make_children(T, k, hi + T->split[k - lo]);
    }
    lo = hi;
    hi += total;
    T->lev[++T->nlev] = lo;
  }
  B->nquad = hi;
}

/* Το κέντρο μάζας και των τεσσάρων παιδιών ενός quad. */
static inline void center_quad(bhtree_t *B, int64_t k) {
  bhquad_t *Q = &B->quad[k];
  for (int c = 0; c < 4; c++) {
    if (Q->next[c] < 0) {
      center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
    } else {
      int32_t cnt;                             /* δεν χρειάζεται: το πλήθος είναι ήδη γνωστό */
      merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]);
    }
  }
}

/* Φάση 4: επίπεδο προς επίπεδο από κάτω· μέσα σε ένα επίπεδο, cilk_for στα quads. */
void atree_centers(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int l = T->nlev - 1; l >= 0; l--) {
    int64_t lo = T->lev[l], hi = T->lev[l + 1];
    if (hi - lo >= PAR_MIN) {
      cilk_for (int64_t k = lo; k < hi; k++) center_quad(B, k);
    } else {
      for (int64_t k = lo; k < hi; k++) center_quad(B, k);
    }
  }
}

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  free(T->hist); free(T->split);
  *T = (atree_t){0};
}
