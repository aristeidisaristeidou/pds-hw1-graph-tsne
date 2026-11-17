/* tree_fixed.c (sequential) -- phases 3-5 with a fixed-depth quadtree.
 * See src/common/tsne.h for the layout and src/common/bh.h for the walk of
 * one point. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>

static void *xmalloc(size_t bytes) {
  void *p = malloc(bytes);
  if (!p) { fprintf(stderr, "tree_fixed: out of memory\n"); exit(1); }
  return p;
}

/* Phase 3: a counting sort of the points by leaf. */
void ftree_build(ftree_t *T, const double *Y, int64_t n, int L) {
  int64_t nleaf = (int64_t)1 << (2 * L);
  if (!T->cell) {
    T->ncell = (4 * nleaf - 1) / 3;
    T->cell = xmalloc((size_t)T->ncell * sizeof *T->cell);
    T->Ys = xmalloc(2 * (size_t)n * sizeof *T->Ys);
    T->perm = xmalloc((size_t)n * sizeof *T->perm);
    T->leaf_of = xmalloc((size_t)n * sizeof *T->leaf_of);
  }
  T->n = n; T->L = L;
  bounding_square(Y, n, &T->x0, &T->y0, &T->side);

  cell_t *leaf = T->cell + (nleaf - 1) / 3;        /* the last level */
  int64_t gmax = ((int64_t)1 << L) - 1;
  double scale = (double)(gmax + 1) / T->side;

  /* 1. The leaf of every point, and how many points every leaf gets. */
  for (int64_t c = 0; c < nleaf; c++) leaf[c].count = 0;
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = (uint32_t)morton_key(Y[2 * i], Y[2 * i + 1], T->x0, T->y0, scale, gmax);
    T->leaf_of[i] = c;
    leaf[c].count++;
  }
  /* 2. Where the points of every leaf start. */
  int32_t pos = 0;
  for (int64_t c = 0; c < nleaf; c++) {
    leaf[c].start = pos;
    pos += leaf[c].count;
  }
  /* 3. Every point to the next free place of its leaf (start moves along). */
  for (int64_t i = 0; i < n; i++) {
    int32_t p = leaf[T->leaf_of[i]].start++;
    T->Ys[2 * p] = Y[2 * i];
    T->Ys[2 * p + 1] = Y[2 * i + 1];
    T->perm[p] = (int32_t)i;
  }
  for (int64_t c = 0; c < nleaf; c++) leaf[c].start -= leaf[c].count;
}

/* Phase 4: the leaves sum their points; every other level sums its four
 * children, from the bottom up. cx, cy hold sums until the last loop. */
void ftree_centers(ftree_t *T) {
  cell_t *cell = T->cell;
  int64_t nleaf = (int64_t)1 << (2 * T->L);
  cell_t *leaf = cell + (nleaf - 1) / 3;

  for (int64_t c = 0; c < nleaf; c++) {
    double sx = 0.0, sy = 0.0;
    for (int64_t p = leaf[c].start; p < leaf[c].start + leaf[c].count; p++) {
      sx += T->Ys[2 * p];
      sy += T->Ys[2 * p + 1];
    }
    leaf[c].cx = sx; leaf[c].cy = sy;
  }
  for (int l = T->L - 1; l >= 0; l--) {
    int64_t first = (((int64_t)1 << (2 * l)) - 1) / 3;
    int64_t count = (int64_t)1 << (2 * l);
    for (int64_t g = first; g < first + count; g++) {
      const cell_t *ch = &cell[4 * g + 1];
      cell[g].start = ch[0].start;
      cell[g].count = ch[0].count + ch[1].count + ch[2].count + ch[3].count;
      cell[g].cx = ch[0].cx + ch[1].cx + ch[2].cx + ch[3].cx;
      cell[g].cy = ch[0].cy + ch[1].cy + ch[2].cy + ch[3].cy;
    }
  }
  for (int64_t g = 0; g < T->ncell; g++) {
    if (cell[g].count > 0) {
      cell[g].cx /= (double)cell[g].count;
      cell[g].cy /= (double)cell[g].count;
    }
  }
}

/* Phase 5: every point on its own; the points are taken in Morton order, so
 * consecutive points walk almost the same cells. */
void ftree_walk(const ftree_t *T, double theta, int m, double *Frep, double *Z) {
  double open2[32];
  open_distances(T->side, theta, T->L, open2);

  double zsum = 0.0;
  for (int64_t i = 0; i < T->n; i++) {
    bh_sum_t s = ftree_point(T, open2, m, i);
    int64_t orig = T->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  for (int64_t k = 0; k < 2 * T->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}

void ftree_free(ftree_t *T) {
  free(T->cell); free(T->Ys); free(T->perm); free(T->leaf_of);
  *T = (ftree_t){0};
}
