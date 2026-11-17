/* tree_adaptive.c (sequential) -- phases 3-5 with an adaptive quadtree.
 * See src/common/tsne.h for the layout and src/common/bh.h for the walk of
 * one point. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)

static void *xmalloc(size_t bytes) {
  void *p = malloc(bytes);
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

/* Phase 3: sort the points by their Morton key at the deepest level D, then
 * lay out the nodes level by level: the node array is also the queue. */
void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  if (!T->Ys) {
    T->Ys = xmalloc(2 * (size_t)n * sizeof *T->Ys);
    for (int b = 0; b < 2; b++) {
      T->kbuf[b] = xmalloc((size_t)n * sizeof *T->kbuf[b]);
      T->ibuf[b] = xmalloc((size_t)n * sizeof *T->ibuf[b]);
    }
    T->capacity = 1024;
    T->node = xmalloc((size_t)T->capacity * sizeof *T->node);
  }
  T->n = n; T->m = m; T->D = D;
  bounding_square(Y, n, &T->x0, &T->y0, &T->side);

  /* 1. Keys, sort, and the points in sorted order. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / T->side;
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], T->x0, T->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T->kbuf, T->ibuf, n, 2 * D);
  T->key = T->kbuf[which];
  T->perm = T->ibuf[which];
  for (int64_t p = 0; p < n; p++) {
    int64_t i = T->perm[p];
    T->Ys[2 * p] = Y[2 * i];
    T->Ys[2 * p + 1] = Y[2 * i + 1];
  }

  /* 2. The nodes. A node with more than m points, above level D, gets four
   * children at the end of the array; its points are split among them by
   * the next two bits of the key. */
  T->node[0] = (node_t){0.0, 0.0, 0, (int32_t)n, -1, 0};
  T->nnode = 1;
  for (int64_t v = 0; v < T->nnode; v++) {
    if (T->node[v].count <= m || T->node[v].level == D) continue;      /* a leaf */
    if (T->nnode + 4 > T->capacity) {
      T->capacity *= 2;
      T->node = realloc(T->node, (size_t)T->capacity * sizeof *T->node);
      if (!T->node) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
    }
    node_t *N = &T->node[v];
    int32_t lo = N->start, hi = N->start + N->count;
    int shift = 2 * (D - N->level - 1);
    int32_t cut[5];
    cut[0] = lo; cut[4] = hi;
    for (int q = 1; q < 4; q++) cut[q] = first_with_digit(T->key, cut[q - 1], hi, shift, (uint64_t)q);
    N->child = (int32_t)T->nnode;
    for (int q = 0; q < 4; q++)
      T->node[T->nnode + q] = (node_t){0.0, 0.0, cut[q], cut[q + 1] - cut[q], -1, N->level + 1};
    T->nnode += 4;
  }
}

/* Phase 4: children come after their parent in the array, so one loop from
 * the end meets every child before its parent. cx, cy hold sums until the
 * last loop. */
void atree_centers(atree_t *T) {
  node_t *node = T->node;
  for (int64_t v = T->nnode - 1; v >= 0; v--) {
    double sx = 0.0, sy = 0.0;
    if (node[v].child < 0) {
      for (int64_t p = node[v].start; p < node[v].start + node[v].count; p++) {
        sx += T->Ys[2 * p];
        sy += T->Ys[2 * p + 1];
      }
    } else {
      const node_t *ch = &node[node[v].child];
      sx = ch[0].cx + ch[1].cx + ch[2].cx + ch[3].cx;
      sy = ch[0].cy + ch[1].cy + ch[2].cy + ch[3].cy;
    }
    node[v].cx = sx; node[v].cy = sy;
  }
  for (int64_t v = 0; v < T->nnode; v++) {
    if (node[v].count > 0) {
      node[v].cx /= (double)node[v].count;
      node[v].cy /= (double)node[v].count;
    }
  }
}

/* Phase 5: every point on its own, in Morton order. */
void atree_walk(const atree_t *T, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(T->side, theta, T->D, open2);

  double zsum = 0.0;
  for (int64_t i = 0; i < T->n; i++) {
    bh_sum_t s = atree_point(T, open2, i);
    int64_t orig = T->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  for (int64_t k = 0; k < 2 * T->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}

void atree_free(atree_t *T) {
  free(T->node); free(T->Ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  *T = (atree_t){0};
}
