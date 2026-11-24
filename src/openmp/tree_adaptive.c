/* tree_adaptive.c (OpenMP) -- phases 3-4 with the adaptive quadtree.
 * The same tree as the sequential version (src/seq/tree_adaptive.c), built
 * in parallel. See src/common/tsne.h for the layout (quads).
 *
 * Build:   1. bounding square (min/max reduction)
 *          2. Morton keys, every point on its own
 *          3. radix sort: every thread counts its own block of keys into its
 *             own histogram, then moves its block (stable: same order as the
 *             sequential sort)
 *          4. the points in sorted order
 *          5. the quads level by level: how many new quads every quad of the
 *             level makes, a prefix sum gives where they go, then all of them
 *             are filled at once
 * Centers: level by level from the bottom, the quads of a level at once.
 */
#include "bh.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)
#define PAR_MIN    256      /* a level with fewer quads is done by one thread */

static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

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
  *x0 = xmin; *y0 = ymin;
  *side = s > 0.0 ? s : 1.0;
}

/* Radix sort, 11 bits per pass, all passes in one parallel region. Thread t
 * owns the keys lo .. hi-1 and the histogram hist[t]. After counting, one
 * thread turns the histograms into starting places: for every digit, thread
 * 0's keys first, then thread 1's, ... so every thread can then move its own
 * keys without asking anyone. Returns which buffer holds the result. */
static int radix_sort(atree_t *T, int64_t n, int keybits) {
  int passes = (keybits + RADIX_BITS - 1) / RADIX_BITS;
  #pragma omp parallel
  {
    int t = omp_get_thread_num(), p = omp_get_num_threads();
    int64_t lo = n * t / p, hi = n * (t + 1) / p;
    int64_t *h = T->hist + (size_t)t * RADIX;
    for (int pass = 0; pass < passes; pass++) {
      int shift = pass * RADIX_BITS, src = pass & 1;
      const uint64_t *k = T->kbuf[src];
      const int32_t *id = T->ibuf[src];
      uint64_t *k2 = T->kbuf[1 - src];
      int32_t *id2 = T->ibuf[1 - src];
      memset(h, 0, RADIX * sizeof *h);
      for (int64_t i = lo; i < hi; i++) h[(k[i] >> shift) & (RADIX - 1)]++;
      #pragma omp barrier
      #pragma omp single
      {
        int64_t sum = 0;
        for (int b = 0; b < RADIX; b++)
          for (int u = 0; u < p; u++) {
            int64_t *c = &T->hist[(size_t)u * RADIX + b];
            int64_t v = *c; *c = sum; sum += v;
          }
      }                                       /* (single ends with a barrier) */
      for (int64_t i = lo; i < hi; i++) {
        int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++;
        k2[q] = k[i];
        id2[q] = id[i];
      }
      #pragma omp barrier                     /* the next pass reads k2 */
    }
  }
  return passes & 1;
}

/* The first position in lo .. hi-1 whose 2 bits at `shift` are >= q. */
static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Quad `at`: the four children of the cell (of level `level` - 1) holding
 * the points lo .. lo+count-1, split by the next two bits of the key. */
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

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
  int p = omp_get_max_threads();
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
  if (T->hist_threads < p) {
    free(T->hist);
    T->hist = xmalloc((size_t)p * RADIX * sizeof *T->hist);
    T->hist_threads = p;
  }
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Keys, sort, and the points in sorted order. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T, n, 2 * D);
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) {
    int64_t i = B->perm[q];
    B->xs[q] = Y[2 * i];
    B->ys[q] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. The quads, one level at a time: quads lo .. hi-1 are the level. */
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
    /* How many children of every quad get a quad of their own. */
    #pragma omp parallel for schedule(static) if (len >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      const bhquad_t *Q = &B->quad[k];
      int s = 0;
      for (int c = 0; c < 4; c++) s += (Q->count[c] > m && Q->level < D);
      T->split[k - lo] = s;
    }
    /* Where they go: after the level, in the order of their parents. */
    int64_t total = 0;
    for (int64_t k = 0; k < len; k++) {
      int32_t v = T->split[k];
      T->split[k] = (int32_t)total;
      total += v;
    }
    if (hi + total > T->capacity) {
      while (hi + total > T->capacity) T->capacity *= 2;
      bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
      memcpy(q, B->quad, (size_t)hi * sizeof *q);
      free(B->quad);
      B->quad = q;
    }
    #pragma omp parallel for schedule(static) if (len >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      int64_t j = hi + T->split[k - lo];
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
    lo = hi;
    hi += total;
    T->lev[++T->nlev] = lo;
  }
  B->nquad = hi;                     /* T->lev[T->nlev] == nquad */
}

/* Phase 4: a level needs the level below it, so the levels go one after
 * the other from the bottom; the quads of one level are independent. */
void atree_centers(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int l = T->nlev - 1; l >= 0; l--) {
    int64_t lo = T->lev[l], hi = T->lev[l + 1];
    #pragma omp parallel for schedule(static) if (hi - lo >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      for (int c = 0; c < 4; c++) {
        if (Q->next[c] < 0) {
          center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
        } else {
          int32_t cnt;
          merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]);
        }
      }
    }
  }
}

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  free(T->hist); free(T->split);
  *T = (atree_t){0};
}
