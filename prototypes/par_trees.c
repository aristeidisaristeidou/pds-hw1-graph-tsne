/* par_trees.c -- prototype, NOT part of the repository. Built against 5b26876.
 *
 * Parallel (OpenMP) build + centers for both trees, against the sequential
 * ones of the repository, at 1..16 threads; and the parallel walk, so that
 * the whole repulsion (build + centers + walk) can be compared per tree.
 *
 *   fixed:    F-hist   counting sort, a histogram of the 4^L leaves per thread
 *             F-radix  radix sort of the leaf numbers (2048 bins per thread)
 *             F-atom   one shared histogram, atomic increments (the order of
 *                      the points inside a leaf is no longer fixed)
 *   adaptive: A-omp    radix sort, then the quads level by level
 *
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -Isrc/common -Istarter \
 *       -o ../prototypes/par_trees ../prototypes/par_trees.c src/seq/tree_fixed.c \
 *       src/seq/tree_adaptive.c src/seq/walk.c src/common/check.c starter/data.c -lmatio -lm
 *   ../prototypes/par_trees data/com-Amazon [reps] [copies]
 * copies > 1: the points of the graph repeated `copies` times, slightly moved
 * (a larger n for the trees; no graph needed).
 */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "data.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXT 64
#define RADIX_BITS 11
#define RADIX (1 << RADIX_BITS)

static void *xalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}
static inline int64_t level_start(int l) { return (((int64_t)1 << (2 * l)) - 1) / 3; }

/* ---- Shared pieces ------------------------------------------------------ */

static void par_bounding_square(const double *Y, int64_t n, double *x0, double *y0, double *side) {
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  #pragma omp parallel for schedule(static) reduction(min:xmin, ymin) reduction(max:xmax, ymax)
  for (int64_t i = 0; i < n; i++) {
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double s = fmax(xmax - xmin, ymax - ymin);
  *x0 = xmin; *y0 = ymin; *side = s > 0.0 ? s : 1.0;
}

/* Stable parallel radix sort: thread t counts its block of keys, the offsets
 * put thread 0's keys of every digit before thread 1's, and each thread then
 * moves its block in order. Same result as the sequential sort. */
static int64_t RH[MAXT][RADIX];
static int par_radix_sort(uint64_t *kbuf[2], int32_t *ibuf[2], int64_t n, int keybits) {
  int src = 0;
  for (int shift = 0; shift < keybits; shift += RADIX_BITS) {
    const uint64_t *k = kbuf[src];
    const int32_t *id = ibuf[src];
    uint64_t *k2 = kbuf[1 - src];
    int32_t *id2 = ibuf[1 - src];
    #pragma omp parallel
    {
      int t = omp_get_thread_num(), p = omp_get_num_threads();
      int64_t lo = n * t / p, hi = n * (t + 1) / p;
      int64_t *h = RH[t];
      memset(h, 0, sizeof RH[0]);
      for (int64_t i = lo; i < hi; i++) h[(k[i] >> shift) & (RADIX - 1)]++;
      #pragma omp barrier
      #pragma omp single
      {
        int64_t sum = 0;
        for (int b = 0; b < RADIX; b++)
          for (int u = 0; u < p; u++) { int64_t c = RH[u][b]; RH[u][b] = sum; sum += c; }
      }
      for (int64_t i = lo; i < hi; i++) {
        int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++;
        k2[q] = k[i];
        id2[q] = id[i];
      }
    }
    src = 1 - src;
  }
  return src;
}

/* Exclusive prefix sum of x[0..len-1] in place, in parallel (blocks). */
static int64_t BS[MAXT + 1];
static void par_prefix_i32(int32_t *x, int64_t len) {
  #pragma omp parallel
  {
    int t = omp_get_thread_num(), p = omp_get_num_threads();
    int64_t lo = len * t / p, hi = len * (t + 1) / p, s = 0;
    for (int64_t c = lo; c < hi; c++) s += x[c];
    BS[t] = s;
    #pragma omp barrier
    #pragma omp single
    { int64_t r = 0; for (int u = 0; u < p; u++) { int64_t v = BS[u]; BS[u] = r; r += v; } }
    int64_t r = BS[t];
    for (int64_t c = lo; c < hi; c++) { int32_t v = x[c]; x[c] = (int32_t)r; r += v; }
  }
}

/* ---- Fixed tree --------------------------------------------------------- */

static void fixed_header(ftree_t *T, const double *Y, int64_t n, int L, int m,
                         bhquad_t **last, int64_t *gmax, double *scale) {
  bhtree_t *B = &T->bh;
  B->n = n; B->levels = L; B->root_leaf = (n <= m);
  T->L = L; T->m = m;
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);
  *last = B->quad + level_start(L - 1);
  *gmax = ((int64_t)1 << L) - 1;
  *scale = (double)(*gmax + 1) / B->side;
}

/* F-hist: a histogram of all the leaves per thread (p * 4^L counters). */
static uint32_t *FH;                     /* [threads][nleaf] */
static void ftree_build_hist(ftree_t *T, const double *Y, int64_t n, int L, int m) {
  bhtree_t *B = &T->bh;
  int64_t nleaf = (int64_t)1 << (2 * L), gmax;
  bhquad_t *last; double scale;
  fixed_header(T, Y, n, L, m, &last, &gmax, &scale);
  #pragma omp parallel
  {
    int t = omp_get_thread_num(), p = omp_get_num_threads();
    uint32_t *h = FH + (size_t)t * nleaf;
    memset(h, 0, (size_t)nleaf * sizeof *h);
    int64_t lo = n * t / p, hi = n * (t + 1) / p;
    for (int64_t i = lo; i < hi; i++) {
      uint32_t c = (uint32_t)morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
      T->leaf_of[i] = c;
      h[c]++;
    }
    #pragma omp barrier
    /* Leaves in blocks: the points in each block, then where each block starts. */
    int64_t clo = nleaf * t / p, chi = nleaf * (t + 1) / p, s = 0;
    for (int64_t c = clo; c < chi; c++)
      for (int u = 0; u < p; u++) s += FH[(size_t)u * nleaf + c];
    BS[t] = s;
    #pragma omp barrier
    #pragma omp single
    { int64_t r = 0; for (int u = 0; u < p; u++) { int64_t v = BS[u]; BS[u] = r; r += v; } }
    int64_t r = BS[t];
    for (int64_t c = clo; c < chi; c++) {
      last[c / 4].start[c % 4] = (int32_t)r;
      int64_t r0 = r;
      for (int u = 0; u < p; u++) {             /* thread u's points of leaf c start here */
        uint32_t v = FH[(size_t)u * nleaf + c];
        FH[(size_t)u * nleaf + c] = (uint32_t)r;
        r += v;
      }
      last[c / 4].count[c % 4] = (int32_t)(r - r0);
    }
    #pragma omp barrier
    for (int64_t i = lo; i < hi; i++) {
      uint32_t q = h[T->leaf_of[i]]++;
      B->xs[q] = Y[2 * i]; B->ys[q] = Y[2 * i + 1]; B->perm[q] = (int32_t)i;
    }
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;
}

/* F-radix: sort the leaf numbers with the parallel radix sort, then find
 * where every leaf starts by binary search. */
static uint64_t *FK[2];
static int32_t *FI[2];
static void ftree_build_radix(ftree_t *T, const double *Y, int64_t n, int L, int m) {
  bhtree_t *B = &T->bh;
  int64_t nleaf = (int64_t)1 << (2 * L), gmax;
  bhquad_t *last; double scale;
  fixed_header(T, Y, n, L, m, &last, &gmax, &scale);
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    FK[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    FI[0][i] = (int32_t)i;
  }
  int w = par_radix_sort(FK, FI, n, 2 * L);
  const uint64_t *key = FK[w];
  const int32_t *idx = FI[w];
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) {
    int64_t i = idx[q];
    B->perm[q] = (int32_t)i; B->xs[q] = Y[2 * i]; B->ys[q] = Y[2 * i + 1];
  }
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < nleaf; c++) {       /* first point with key >= c */
    int64_t lo = 0, hi = n;
    while (lo < hi) { int64_t mid = (lo + hi) / 2; if (key[mid] < (uint64_t)c) lo = mid + 1; else hi = mid; }
    last[c / 4].start[c % 4] = (int32_t)lo;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < nleaf; c++) {
    int64_t e = c + 1 < nleaf ? last[(c + 1) / 4].start[(c + 1) % 4] : n;
    last[c / 4].count[c % 4] = (int32_t)(e - last[c / 4].start[c % 4]);
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;
}

/* F-atom: one histogram, atomic increments; atomic cursors to scatter. */
static int32_t *FC, *FCUR;               /* [nleaf] */
static void ftree_build_atomic(ftree_t *T, const double *Y, int64_t n, int L, int m) {
  bhtree_t *B = &T->bh;
  int64_t nleaf = (int64_t)1 << (2 * L), gmax;
  bhquad_t *last; double scale;
  fixed_header(T, Y, n, L, m, &last, &gmax, &scale);
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < nleaf; c++) FC[c] = 0;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = (uint32_t)morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->leaf_of[i] = c;
    __atomic_fetch_add(&FC[c], 1, __ATOMIC_RELAXED);
  }
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < nleaf; c++) { last[c / 4].count[c % 4] = FC[c]; FCUR[c] = FC[c]; }
  par_prefix_i32(FCUR, nleaf);
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < nleaf; c++) last[c / 4].start[c % 4] = FCUR[c];
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    int32_t q = __atomic_fetch_add(&FCUR[T->leaf_of[i]], 1, __ATOMIC_RELAXED);
    B->xs[q] = Y[2 * i]; B->ys[q] = Y[2 * i + 1]; B->perm[q] = (int32_t)i;
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;
}

/* Centers: the same loops as the sequential version, every level in parallel. */
static void ftree_centers_omp(ftree_t *T) {
  bhtree_t *B = &T->bh;
  int L = T->L, m = T->m;
  int64_t first = level_start(L - 1), count = (int64_t)1 << (2 * (L - 1));
  #pragma omp parallel for schedule(static) if (count >= 256)
  for (int64_t g = first; g < first + count; g++) {
    bhquad_t *Q = &B->quad[g];
    Q->level = L;
    for (int c = 0; c < 4; c++) {
      center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
      Q->next[c] = -1;
    }
  }
  for (int l = L - 2; l >= 0; l--) {
    first = level_start(l); count = (int64_t)1 << (2 * l);
    #pragma omp parallel for schedule(static) if (count >= 256)
    for (int64_t g = first; g < first + count; g++) {
      bhquad_t *Q = &B->quad[g];
      Q->level = l + 1;
      for (int c = 0; c < 4; c++) {
        int64_t h = 4 * g + 1 + c;
        const bhquad_t *K = &B->quad[h];
        merge_children(K, &Q->count[c], &Q->cx[c], &Q->cy[c]);
        Q->start[c] = K->start[0];
        Q->next[c] = Q->count[c] > m ? (int32_t)h : -1;
      }
    }
  }
}

/* ---- Adaptive tree ------------------------------------------------------ */

static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1; else hi = mid;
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
  for (int c = 0; c < 4; c++) { Q->start[c] = cut[c]; Q->count[c] = cut[c + 1] - cut[c]; }
}

static int32_t *SPL;                     /* splits per quad of a level */
static int64_t SPLcap;
static int64_t LEV[66];                  /* level d holds quads LEV[d] .. LEV[d+1]-1 */
static int NLEV;

static void atree_build_omp(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int w = par_radix_sort(T->kbuf, T->ibuf, n, 2 * D);
  T->key = T->kbuf[w];
  B->perm = T->ibuf[w];
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) {
    int64_t i = B->perm[q];
    B->xs[q] = Y[2 * i]; B->ys[q] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  B->nquad = 0; NLEV = 0;
  if (B->root_leaf) return;
  fill_quad(T, 0, 0, (int32_t)n, 1);
  int64_t lo = 0, hi = 1;
  LEV[NLEV++] = 0;
  while (lo < hi) {
    int64_t len = hi - lo;
    if (len > SPLcap) { free(SPL); SPLcap = 2 * len; SPL = xalloc((size_t)SPLcap * sizeof *SPL); }
    #pragma omp parallel for schedule(static) if (len >= 256)
    for (int64_t k = lo; k < hi; k++) {
      const bhquad_t *Q = &B->quad[k];
      int s = 0;
      for (int c = 0; c < 4; c++) s += (Q->count[c] > m && Q->level < D);
      SPL[k - lo] = s;
    }
    int64_t total = 0;                        /* where each quad's new quads go */
    for (int64_t k = 0; k < len; k++) { int32_t v = SPL[k]; SPL[k] = (int32_t)total; total += v; }
    if (hi + total > T->capacity) {
      while (hi + total > T->capacity) T->capacity *= 2;
      bhquad_t *nq = xalloc((size_t)T->capacity * sizeof *nq);
      memcpy(nq, B->quad, (size_t)hi * sizeof *nq);
      free(B->quad);
      B->quad = nq;
    }
    #pragma omp parallel for schedule(static) if (len >= 256)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      int64_t j = hi + SPL[k - lo];
      for (int c = 0; c < 4; c++) {
        if (Q->count[c] > m && Q->level < D) {
          Q->next[c] = (int32_t)j;
          fill_quad(T, j, Q->start[c], Q->count[c], Q->level + 1);
          j++;
        } else {
          Q->next[c] = -1;
        }
      }
    }
    lo = hi; hi += total;
    LEV[NLEV++] = lo;
  }
  B->nquad = hi;
  NLEV--;                                      /* LEV[NLEV] == nquad */
}

static void atree_centers_omp(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int d = NLEV - 1; d >= 0; d--) {
    int64_t lo = LEV[d], hi = LEV[d + 1];
    #pragma omp parallel for schedule(static) if (hi - lo >= 256)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      for (int c = 0; c < 4; c++) {
        if (Q->next[c] < 0)
          center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
        else { int32_t cnt; merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]); }
      }
    }
  }
}

/* ---- The walk with threads ---------------------------------------------- */

static void walk_omp(const bhtree_t *B, double theta, double *F, double *Z) {
  double open2[64], z = 0.0;
  open_distances(B->side, theta, B->levels, open2);
  #pragma omp parallel for schedule(dynamic, 256) reduction(+:z)
  for (int64_t i = 0; i < B->n; i++) {
    bh_sum_t s = bh_point(B, open2, i);
    int64_t o = B->perm[i];
    F[2 * o] = s.fx; F[2 * o + 1] = s.fy; z += s.z;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * B->n; k++) F[k] /= z;
  *Z = z;
}

/* ---- Checks ------------------------------------------------------------- */

static int same_tree(const bhtree_t *a, const bhtree_t *b, int check_order) {
  if (a->nquad != b->nquad || a->root_leaf != b->root_leaf || a->side != b->side) return 0;
  for (int64_t k = 0; k < a->nquad; k++) {
    const bhquad_t *P = &a->quad[k], *Q = &b->quad[k];
    if (P->level != Q->level) return 0;
    for (int c = 0; c < 4; c++)
      if (P->count[c] != Q->count[c] || P->start[c] != Q->start[c] || P->next[c] != Q->next[c] ||
          (check_order && (P->cx[c] != Q->cx[c] || P->cy[c] != Q->cy[c])))
        return 0;
  }
  if (check_order)
    for (int64_t q = 0; q < a->n; q++)
      if (a->xs[q] != b->xs[q] || a->ys[q] != b->ys[q] || a->perm[q] != b->perm[q]) return 0;
  return 1;
}

/* ---- The experiment ----------------------------------------------------- */

static char *FLUSH;                       /* written before each timed build: */
static void flush_caches(void) {          /* as after the attraction in a run */
  memset(FLUSH, 1, 64u << 20);
}
static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}
static double med(double *x, int k) { qsort(x, (size_t)k, sizeof *x, cmpd); return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]); }

#define NV 6
static const char *NAME[NV] = {"F-seq", "F-hist", "F-radix", "F-atom", "A-seq", "A-omp"};

int main(int argc, char **argv) {
  state_t S;
  if (argc < 2 || read_state(argv[1], &S)) { fprintf(stderr, "usage: %s data/<graph> [reps] [copies]\n", argv[0]); return 1; }
  int reps = argc > 2 ? atoi(argv[2]) : 9, copies = argc > 3 ? atoi(argv[3]) : 1;
  int64_t n = S.n * copies;
  double *Y = xalloc(2 * (size_t)n * sizeof *Y);
  for (int j = 0; j < copies; j++)
    for (int64_t i = 0; i < S.n; i++) {
      int64_t k = j * S.n + i;
      Y[2 * k] = S.Y0[2 * i] + 0.05 * j * sin(1.7 * (double)i);
      Y[2 * k + 1] = S.Y0[2 * i + 1] + 0.05 * j * cos(2.3 * (double)i);
    }
  int L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < n) L++;
  int m = 16, D = 16, PMAX = 16;
  int64_t nleaf = (int64_t)1 << (2 * L);
  printf("== %s x %d: n = %lld; fixed L = %d (%lld leaves), m = %d; adaptive D = %d\n",
         argv[1], copies, (long long)n, L, (long long)nleaf, m, D);

  FLUSH = xalloc(64u << 20);
  FH = xalloc((size_t)PMAX * nleaf * sizeof *FH);
  for (int b = 0; b < 2; b++) { FK[b] = xalloc((size_t)n * sizeof *FK[b]); FI[b] = xalloc((size_t)n * sizeof *FI[b]); }
  FC = xalloc((size_t)nleaf * sizeof *FC); FCUR = xalloc((size_t)nleaf * sizeof *FCUR);

  /* Trees: allocated (and first touched) by the sequential code of the repository. */
  ftree_t F[4] = {{0}}; atree_t A[2] = {{0}};
  for (int v = 0; v < 4; v++) { ftree_build(&F[v], Y, n, L, m); ftree_centers(&F[v]); }
  for (int v = 0; v < 2; v++) { atree_build(&A[v], Y, n, m, D); atree_centers(&A[v]); }
  double *Fw = xalloc(2 * (size_t)n * sizeof *Fw), *Fs = xalloc(2 * (size_t)n * sizeof *Fs), Zw, Zs;

  /* Correctness at 16 threads: the parallel trees against the sequential ones. */
  omp_set_num_threads(PMAX);
  ftree_build_hist(&F[1], Y, n, L, m);  ftree_centers_omp(&F[1]);
  ftree_build_radix(&F[2], Y, n, L, m); ftree_centers_omp(&F[2]);
  ftree_build_atomic(&F[3], Y, n, L, m); ftree_centers_omp(&F[3]);
  atree_build_omp(&A[1], Y, n, m, D);   atree_centers_omp(&A[1]);
  printf("same tree as sequential (16 threads): F-hist %s, F-radix %s, F-atom %s (counts/starts only: %s), A-omp %s\n",
         same_tree(&F[0].bh, &F[1].bh, 1) ? "yes" : "NO", same_tree(&F[0].bh, &F[2].bh, 1) ? "yes" : "NO",
         same_tree(&F[0].bh, &F[3].bh, 1) ? "yes" : "no", same_tree(&F[0].bh, &F[3].bh, 0) ? "yes" : "NO",
         same_tree(&A[0].bh, &A[1].bh, 1) ? "yes" : "NO");
  bh_walk(&F[0].bh, S.theta, Fs, &Zs); walk_omp(&F[3].bh, S.theta, Fw, &Zw);
  printf("walk on the F-atom tree vs sequential: F %.1e, Z %.1e\n", rel_max_err(Fw, Fs, 2 * n), fabs(Zw - Zs) / Zs);

  const int P[] = {1, 2, 4, 8, 16};
  double bt[5][NV], ct[5][NV], wf[5], wa[5];
  double *sb = xalloc((size_t)reps * sizeof(double)), *sc = xalloc((size_t)reps * sizeof(double));
  double (*SB)[64] = xalloc(NV * 64 * sizeof(double)), (*SC)[64] = xalloc(NV * 64 * sizeof(double));
  double SW[2][64];
  for (int pi = 0; pi < 5; pi++) {
    omp_set_num_threads(P[pi]);
    for (int r = 0; r < reps; r++) {            /* variants interleaved */
      for (int v = 0; v < NV; v++) {
        flush_caches();
        double t0 = now();
        switch (v) {
          case 0: ftree_build(&F[0], Y, n, L, m); break;
          case 1: ftree_build_hist(&F[1], Y, n, L, m); break;
          case 2: ftree_build_radix(&F[2], Y, n, L, m); break;
          case 3: ftree_build_atomic(&F[3], Y, n, L, m); break;
          case 4: atree_build(&A[0], Y, n, m, D); break;
          case 5: atree_build_omp(&A[1], Y, n, m, D); break;
        }
        double t1 = now();
        switch (v) {
          case 0: ftree_centers(&F[0]); break;
          case 1: case 2: case 3: ftree_centers_omp(&F[v]); break;
          case 4: atree_centers(&A[0]); break;
          case 5: atree_centers_omp(&A[1]); break;
        }
        double t2 = now();
        SB[v][r] = t1 - t0; SC[v][r] = t2 - t1;
      }
      double t0 = now(); walk_omp(&F[1].bh, S.theta, Fw, &Zw); SW[0][r] = now() - t0;
      t0 = now(); walk_omp(&A[1].bh, S.theta, Fw, &Zw); SW[1][r] = now() - t0;
    }
    for (int v = 0; v < NV; v++) {
      memcpy(sb, SB[v], (size_t)reps * sizeof *sb); bt[pi][v] = med(sb, reps);
      memcpy(sc, SC[v], (size_t)reps * sizeof *sc); ct[pi][v] = med(sc, reps);
    }
    memcpy(sb, SW[0], (size_t)reps * sizeof *sb); wf[pi] = med(sb, reps);
    memcpy(sb, SW[1], (size_t)reps * sizeof *sb); wa[pi] = med(sb, reps);
  }
  printf("build + centers, ms (median of %d; caches flushed before each)\n   p |", reps);
  for (int v = 0; v < NV; v++) printf(" %16s", NAME[v]);
  printf("\n");
  for (int pi = 0; pi < 5; pi++) {
    printf("  %2d |", P[pi]);
    for (int v = 0; v < NV; v++) printf("   %6.2f + %5.2f", 1e3 * bt[pi][v], 1e3 * ct[pi][v]);
    printf("\n");
  }
  printf("whole repulsion, ms: best fixed build + centers + walk | adaptive (A-omp) build + centers + walk\n");
  for (int pi = 0; pi < 5; pi++) {
    int bv = 1;
    for (int v = 2; v <= 3; v++) if (bt[pi][v] + ct[pi][v] < bt[pi][bv] + ct[pi][bv]) bv = v;
    double tf = bt[pi][bv] + ct[pi][bv], ta = bt[pi][5] + ct[pi][5];
    printf("  %2d | fixed (%s) %6.2f + %7.2f = %7.2f (tree %4.1f%%) | adaptive %6.2f + %7.2f = %7.2f (tree %4.1f%%)\n",
           P[pi], NAME[bv], 1e3 * tf, 1e3 * wf[pi], 1e3 * (tf + wf[pi]), 100 * tf / (tf + wf[pi]),
           1e3 * ta, 1e3 * wa[pi], 1e3 * (ta + wa[pi]), 100 * ta / (ta + wa[pi]));
  }
  return 0;
}
