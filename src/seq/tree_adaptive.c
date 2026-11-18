/* tree_adaptive.c (sequential) -- phases 3-4 with an adaptive quadtree.
 * See src/common/tsne.h for the layout (quads) and src/common/bh.h. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)

static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

/* Sort the points by key: a radix sort, 11 bits at a time from the lowest.
 * Every pass is a counting sort that keeps the order of equal digits. The
 * result is in kbuf[which], ibuf[which]; returns which. */
static int radix_sort(uint64_t *kbuf[2], int32_t *ibuf[2], int64_t n, int keybits) {
  int src = 0;
  for (int shift = 0; shift < keybits; shift += RADIX_BITS) {
    const uint64_t *k = kbuf[src];
    const int32_t *id = ibuf[src];
    uint64_t *k2 = kbuf[1 - src];
    int32_t *id2 = ibuf[1 - src];
    int64_t pos[RADIX];
    memset(pos, 0, sizeof pos);
    for (int64_t i = 0; i < n; i++) pos[(k[i] >> shift) & (RADIX - 1)]++;
    int64_t sum = 0;
    for (int b = 0; b < RADIX; b++) { int64_t c = pos[b]; pos[b] = sum; sum += c; }
    for (int64_t i = 0; i < n; i++) {
      int64_t p = pos[(k[i] >> shift) & (RADIX - 1)]++;
      k2[p] = k[i];
      id2[p] = id[i];
    }
    src = 1 - src;
  }
  return src;
}

/* The first position in lo .. hi-1 whose 2 bits at `shift` are >= q
 * (the keys in that range are sorted and agree above those bits). */
static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* A new quad: the four children of the cell of level `level` - 1 that holds
 * the points lo .. lo+count-1, split by the next two bits of the key. */
static void new_quad(atree_t *T, int32_t lo, int32_t count, int level) {
  bhtree_t *B = &T->bh;
  if (B->nquad == T->capacity) {
    T->capacity *= 2;
    bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
    memcpy(q, B->quad, (size_t)B->nquad * sizeof *q);
    free(B->quad);
    B->quad = q;
  }
  bhquad_t *Q = &B->quad[B->nquad++];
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

/* Phase 3: sort the points by their Morton key at the deepest level D, then
 * create the quads level by level: the quad array is also the queue. */
void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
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
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Keys, sort, and the points in sorted order. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T->kbuf, T->ibuf, n, 2 * D);
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  for (int64_t p = 0; p < n; p++) {
    int64_t i = B->perm[p];
    B->xs[p] = Y[2 * i];
    B->ys[p] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. The quads. A child with more than m points, above level D, gets a
   * quad of its own at the end of the array. */
  B->nquad = 0;
  if (B->root_leaf) return;
  new_quad(T, 0, (int32_t)n, 1);
  for (int64_t k = 0; k < B->nquad; k++) {
    for (int c = 0; c < 4; c++) {
      bhquad_t *Q = &B->quad[k];               /* again: new_quad may move the array */
      if (Q->count[c] > m && Q->level < D) {
        Q->next[c] = (int32_t)B->nquad;
        new_quad(T, Q->start[c], Q->count[c], Q->level + 1);
      } else {
        Q->next[c] = -1;
      }
    }
  }
}

/* Phase 4: the children of a quad come after it, so one loop from the end
 * meets every quad after the quads of its children. */
void atree_centers(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int64_t k = B->nquad - 1; k >= 0; k--) {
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

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  *T = (atree_t){0};
}
