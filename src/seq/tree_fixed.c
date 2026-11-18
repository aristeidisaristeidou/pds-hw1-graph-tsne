/* tree_fixed.c (sequential) -- phases 3-4 with a fixed-depth quadtree.
 * See src/common/tsne.h for the layout (quads) and src/common/bh.h. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>

static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_fixed: out of memory\n"); exit(1); }
  return p;
}

/* The first quad of level l: the cells of level l, (4^l - 1)/3. */
static inline int64_t level_start(int l) { return (((int64_t)1 << (2 * l)) - 1) / 3; }

/* Phase 3: a counting sort of the points by leaf. Leaf c (its Morton number
 * on the grid) is child c%4 of quad level_start(L-1) + c/4. */
void ftree_build(ftree_t *T, const double *Y, int64_t n, int L, int m) {
  bhtree_t *B = &T->bh;
  int64_t nleaf = (int64_t)1 << (2 * L);
  if (!B->quad) {
    B->nquad = level_start(L);
    B->quad = xmalloc((size_t)B->nquad * sizeof *B->quad);
    B->xs = xmalloc((size_t)(n + 4) * sizeof *B->xs);
    B->ys = xmalloc((size_t)(n + 4) * sizeof *B->ys);
    B->perm = xmalloc((size_t)n * sizeof *B->perm);
    T->leaf_of = xmalloc((size_t)n * sizeof *T->leaf_of);
  }
  B->n = n; B->levels = L; B->root_leaf = (n <= m);
  T->L = L; T->m = m;
  bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  bhquad_t *last = B->quad + level_start(L - 1);   /* the quads holding the leaves */
  int64_t gmax = ((int64_t)1 << L) - 1;
  double scale = (double)(gmax + 1) / B->side;

  /* 1. The leaf of every point, and how many points every leaf gets. */
  for (int64_t g = 0; g < nleaf / 4; g++)
    for (int c = 0; c < 4; c++) last[g].count[c] = 0;
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = (uint32_t)morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->leaf_of[i] = c;
    last[c / 4].count[c % 4]++;
  }
  /* 2. Where the points of every leaf start (leaves in Morton order). */
  int32_t pos = 0;
  for (int64_t c = 0; c < nleaf; c++) {
    last[c / 4].start[c % 4] = pos;
    pos += last[c / 4].count[c % 4];
  }
  /* 3. Every point to the next free place of its leaf (start moves along). */
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = T->leaf_of[i];
    int32_t p = last[c / 4].start[c % 4]++;
    B->xs[p] = Y[2 * i];
    B->ys[p] = Y[2 * i + 1];
    B->perm[p] = (int32_t)i;
  }
  for (int64_t c = 0; c < nleaf; c++) last[c / 4].start[c % 4] -= last[c / 4].count[c % 4];
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;
}

/* Phase 4: the leaves from their points, then every level from its children,
 * from the bottom up. Quad g holds the children 4g+1+c of cell g; the
 * children of child h = 4g+1+c are in quad h. */
void ftree_centers(ftree_t *T) {
  bhtree_t *B = &T->bh;
  int L = T->L, m = T->m;

  int64_t first = level_start(L - 1), count = (int64_t)1 << (2 * (L - 1));
  for (int64_t g = first; g < first + count; g++) {
    bhquad_t *Q = &B->quad[g];
    Q->level = L;
    for (int c = 0; c < 4; c++) {
      center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
      Q->next[c] = -1;                                   /* a leaf */
    }
  }
  for (int l = L - 2; l >= 0; l--) {
    first = level_start(l); count = (int64_t)1 << (2 * l);
    for (int64_t g = first; g < first + count; g++) {
      bhquad_t *Q = &B->quad[g];
      Q->level = l + 1;
      for (int c = 0; c < 4; c++) {
        int64_t h = 4 * g + 1 + c;
        const bhquad_t *K = &B->quad[h];                   /* h's children */
        merge_children(K, &Q->count[c], &Q->cx[c], &Q->cy[c]);
        Q->start[c] = K->start[0];
        Q->next[c] = Q->count[c] > m ? (int32_t)h : -1;  /* at most m: direct */
      }
    }
  }
}

void ftree_free(ftree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys); free(T->bh.perm); free(T->leaf_of);
  *T = (ftree_t){0};
}
