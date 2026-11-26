/* tree_adaptive.c (Pthreads) -- φάσεις 3-4 με το adaptive quadtree.
 * Ίδιο δέντρο με τη σειριακή έκδοση· ίδια βήματα με το src/openmp/tree_adaptive.c (εκεί
 * εξηγούνται αναλυτικά): τετράγωνο, κλειδιά Morton, radix sort με ιστόγραμμα ανά thread,
 * σημεία στη νέα σειρά, quads επίπεδο προς επίπεδο· κέντρα από κάτω προς τα πάνω. */
#include "bh.h"
#include "pool.h"
#include "radix.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)
#define PAR_MIN    256      /* επίπεδο με λιγότερα quads: το κάνει μόνος ο αρχηγός */
#define QUAD_CHUNK 32       /* quads ανά κομμάτι στα επίπεδα και στα κέντρα (D1 του OpenMP) */

static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

/* ---- Το τετράγωνο: κάθε thread τα min/max του μπλοκ του στη θέση του, ο αρχηγός τα
 *      ενώνει (το reduction(min/max) του OpenMP). ---- */
typedef struct { team_t *T; const double *Y; } box_t;

static void box_chunk(int64_t lo, int64_t hi, int t, void *c) {
  box_t *a = c;
  const double *Y = a->Y;
  double xmin = Y[2 * lo], xmax = xmin, ymin = Y[2 * lo + 1], ymax = ymin;
  for (int64_t i = lo; i < hi; i++) {
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double *s = team_slot(a->T, t);
  s[0] = xmin; s[1] = xmax; s[2] = ymin; s[3] = ymax; s[4] = 1.0;   /* s[4]: έχει τιμές */
}

static void par_bounding_square(team_t *T, const double *Y, int64_t n,
                                double *x0, double *y0, double *side) {
  int p = team_size(T);
  for (int t = 0; t < p; t++) team_slot(T, t)[4] = 0.0;   /* μπλοκ χωρίς σημεία (n < p) */
  box_t a = {T, Y};
  par_static(T, n, box_chunk, &a);
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int t = 0; t < p; t++) {
    const double *s = team_slot(T, t);
    if (s[4] == 0.0) continue;
    if (s[0] < xmin) xmin = s[0];
    if (s[1] > xmax) xmax = s[1];
    if (s[2] < ymin) ymin = s[2];
    if (s[3] > ymax) ymax = s[3];
  }
  double sd = fmax(xmax - xmin, ymax - ymin);
  *x0 = xmin; *y0 = ymin;
  *side = sd > 0.0 ? sd : 1.0;
}

/* ---- Κλειδιά Morton και τα σημεία στη νέα σειρά: ίσο κόστος ανά σημείο, ίσα μπλοκ ---- */
typedef struct { atree_t *T; const double *Y; double scale; int64_t gmax; } keys_t;

static void keys_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  keys_t *a = c;
  bhtree_t *B = &a->T->bh;
  for (int64_t i = lo; i < hi; i++) {
    a->T->kbuf[0][i] = morton_key(a->Y[2 * i], a->Y[2 * i + 1], B->x0, B->y0, a->scale, a->gmax);
    a->T->ibuf[0][i] = (int32_t)i;
  }
}

static void permute_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  keys_t *a = c;
  bhtree_t *B = &a->T->bh;
  for (int64_t q = lo; q < hi; q++) {
    int64_t i = B->perm[q];
    B->xs[q] = a->Y[2 * i];
    B->ys[q] = a->Y[2 * i + 1];
  }
}

/* ---- Radix sort: όλα τα περάσματα σε μία δουλειά, με barriers ανάμεσα: μετρά το μπλοκ του
 *      -> barrier -> τα σύνολα των ψηφίων του κομματιού του (radix.h) -> barrier -> οι αρχικές
 *      θέσεις των ψηφίων του -> barrier -> μετακινεί το μπλοκ του -> barrier. Το prefix sum
 *      γίνεται παράλληλα (πριν: μόνο ο αρχηγός, ~0,55 ms ανά εκτέλεση στο k49 με 15-16
 *      threads)· οι θέσεις είναι ίδιες με τις σειριακές, άρα και η ταξινόμηση. ---- */
typedef struct { team_t *team; atree_t *T; int64_t n; int passes; } radix_t;

static void radix_job(int t, void *c) {
  radix_t *a = c;
  atree_t *T = a->T;
  int p = team_size(a->team);
  int64_t lo = a->n * t / p, hi = a->n * (t + 1) / p;
  int64_t *h = T->hist + (size_t)t * RADIX;
  for (int pass = 0; pass < a->passes; pass++) {
    int shift = pass * RADIX_BITS, src = pass & 1;
    const uint64_t *k = T->kbuf[src];
    const int32_t *id = T->ibuf[src];
    uint64_t *k2 = T->kbuf[1 - src];
    int32_t *id2 = T->ibuf[1 - src];
    memset(h, 0, RADIX * sizeof *h);
    for (int64_t i = lo; i < hi; i++) h[(k[i] >> shift) & (RADIX - 1)]++;
    team_barrier(a->team, t);                 /* όλα τα ιστογράμματα έτοιμα */
    int64_t *tot = T->hist + (size_t)p * RADIX;   /* ανά ψηφίο (radix.h) */
    int64_t *rs = tot + RADIX;                    /* ανά thread: πόσα κλειδιά στο κομμάτι του */
    int d0 = RADIX * t / p, d1 = RADIX * (t + 1) / p;
    rs[t] = radix_digit_totals(T->hist, p, RADIX, d0, d1, tot);
    team_barrier(a->team, t);                 /* όλα τα σύνολα έτοιμα */
    int64_t base = 0;
    for (int u = 0; u < t; u++) base += rs[u];
    radix_digit_offsets(T->hist, p, RADIX, d0, d1, base, tot);
    team_barrier(a->team, t);                 /* οι αρχικές θέσεις έτοιμες */
    for (int64_t i = lo; i < hi; i++) {
      int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++;
      k2[q] = k[i];
      id2[q] = id[i];
    }
    team_barrier(a->team, t);                 /* το επόμενο πέρασμα διαβάζει τον k2 */
  }
}

/* ---- Τα quads, ίδια με το OpenMP ---- */
static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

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

/* Ένα επίπεδο (quads lo ... hi-1). Οι μονάδες του κομματιού μετρούν από το lo του επιπέδου. */
typedef struct { atree_t *T; int64_t lo, hi; int m, D; } level_t;

static void split_chunk(int64_t a0, int64_t a1, int t, void *c) {
  (void)t;
  level_t *a = c;
  for (int64_t k = a->lo + a0; k < a->lo + a1; k++) {
    const bhquad_t *Q = &a->T->bh.quad[k];
    int s = 0;
    for (int q = 0; q < 4; q++) s += (Q->count[q] > a->m && Q->level < a->D);
    a->T->split[k - a->lo] = s;
  }
}

static void children_chunk(int64_t a0, int64_t a1, int t, void *c) {
  (void)t;
  level_t *a = c;
  atree_t *T = a->T;
  for (int64_t k = a->lo + a0; k < a->lo + a1; k++) {
    bhquad_t *Q = &T->bh.quad[k];
    int64_t j = a->hi + T->split[k - a->lo];
    for (int q = 0; q < 4; q++) {
      if (Q->count[q] > a->m && Q->level < a->D) {
        Q->next[q] = (int32_t)j;
        fill_quad(T, j, Q->start[q], Q->count[q], Q->level + 1);
        j++;
      } else {
        Q->next[q] = -1;
      }
    }
  }
}

/* Μικρό επίπεδο: μόνος ο αρχηγός (μία δουλειά για όλους θα κόστιζε πιο πολύ). */
static void level_loop(team_t *team, int64_t len, chunk_fn fn, level_t *a) {
  if (len >= PAR_MIN) par_for(team, len, QUAD_CHUNK, fn, a, 0);
  else fn(0, len, 0, a);
}

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  team_t *team = team_current();
  PROF_PHASE(team, PH_BUILD);
  bhtree_t *B = &T->bh;
  int p = team_size(team);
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
  if (T->hist_threads < p) {                 /* ένα ιστόγραμμα 16 KB ανά thread, και δύο ακόμα
                                              * γραμμές για το prefix sum (radix.h) */
    free(T->hist);
    T->hist = xmalloc((size_t)(p + 2) * RADIX * sizeof *T->hist);
    T->hist_threads = p;
  }
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  par_bounding_square(team, Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Κλειδιά, ταξινόμηση, σημεία στη νέα σειρά. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  keys_t kk = {T, Y, (double)(gmax + 1) / B->side, gmax};
  par_static(team, n, keys_chunk, &kk);
  radix_t r = {team, T, n, (2 * D + RADIX_BITS - 1) / RADIX_BITS};
  team_run(team, radix_job, &r);
  int which = r.passes & 1;
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  par_static(team, n, permute_chunk, &kk);
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. Τα quads, ένα επίπεδο τη φορά: μέτρημα, prefix sum (ο αρχηγός), γέμισμα. */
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
    level_t lv = {T, lo, hi, m, D};
    level_loop(team, len, split_chunk, &lv);
    int64_t total = 0;
    for (int64_t k = 0; k < len; k++) {
      int32_t v = T->split[k];
      T->split[k] = (int32_t)total;
      total += v;
    }
    if (hi + total > T->capacity) {          /* μεγαλώνει ΠΡΙΝ γράψουν τα threads */
      while (hi + total > T->capacity) T->capacity *= 2;
      bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
      memcpy(q, B->quad, (size_t)hi * sizeof *q);
      free(B->quad);
      B->quad = q;
    }
    level_loop(team, len, children_chunk, &lv);
    lo = hi;
    hi += total;
    T->lev[++T->nlev] = lo;
  }
  B->nquad = hi;
}

/* ---- Φάση 4: τα κέντρα, επίπεδο προς επίπεδο από κάτω ---- */
typedef struct { atree_t *T; int64_t lo; } cent_t;

static void centers_chunk(int64_t a0, int64_t a1, int t, void *c) {
  (void)t;
  cent_t *a = c;
  bhtree_t *B = &a->T->bh;
  for (int64_t k = a->lo + a0; k < a->lo + a1; k++) {
    bhquad_t *Q = &B->quad[k];
    for (int q = 0; q < 4; q++) {
      if (Q->next[q] < 0) {
        center_of_points(B->xs, B->ys, Q->start[q], Q->count[q], &Q->cx[q], &Q->cy[q]);
      } else {
        int32_t cnt;
        merge_children(&B->quad[Q->next[q]], &cnt, &Q->cx[q], &Q->cy[q]);
      }
    }
  }
}

void atree_centers(atree_t *T) {
  team_t *team = team_current();
  PROF_PHASE(team, PH_CENTERS);
  for (int l = T->nlev - 1; l >= 0; l--) {
    cent_t a = {T, T->lev[l]};
    int64_t len = T->lev[l + 1] - T->lev[l];
    if (len >= PAR_MIN) par_for(team, len, QUAD_CHUNK, centers_chunk, &a, 0);
    else centers_chunk(0, len, 0, &a);
  }
}

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  free(T->hist); free(T->split);
  *T = (atree_t){0};
}
