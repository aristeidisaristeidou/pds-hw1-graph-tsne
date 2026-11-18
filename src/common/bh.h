/* bh.h -- Barnes-Hut: the work for ONE point, the same in every version and
 * (as far as possible) in both trees. static inline, like kernels.h.
 *
 * Both trees keep the points sorted in Morton (Z) order, in Ys, so that the
 * points of any cell are consecutive: start .. start+count-1.
 */
#ifndef BH_H
#define BH_H
#include "tsne.h"
#include <math.h>

/* What one point has collected: the unnormalized repulsion and its part of Z. */
typedef struct { double fx, fy, z; } bh_sum_t;

/* ---- Geometry ---------------------------------------------------------- */

/* The smallest square [x0, x0+side] x [y0, y0+side] holding all the points. */
static inline void bounding_square(const double *Y, int64_t n,
                                   double *x0, double *y0, double *side) {
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int64_t i = 1; i < n; i++) {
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

/* Bit b of v goes to bit 2b (v < 2^32). */
static inline uint64_t spread_bits(uint64_t v) {
  v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
  v = (v | (v << 8))  & 0x00FF00FF00FF00FFull;
  v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0Full;
  v = (v | (v << 2))  & 0x3333333333333333ull;
  v = (v | (v << 1))  & 0x5555555555555555ull;
  return v;
}

/* The Morton key of a point on a grid of (gmax+1) x (gmax+1) cells over the
 * square; scale = (gmax+1) / side. The bits of the column and of the row
 * are interleaved, so the first 2l bits of the key name the cell of the
 * point at level l of the quadtree.                                        */
static inline uint64_t morton_key(double x, double y, double x0, double y0,
                                  double scale, int64_t gmax) {
  int64_t ix = (int64_t)((x - x0) * scale);
  int64_t iy = (int64_t)((y - y0) * scale);
  if (ix > gmax) ix = gmax;       /* the points on the far sides of the square */
  if (iy > gmax) iy = gmax;
  return spread_bits((uint64_t)ix) | (spread_bits((uint64_t)iy) << 1);
}

/* open2[l]: a cell of level l is far enough from a point at distance d from
 * its center of mass when  r / d < theta,  r the diagonal of the cell, that
 * is when  d^2 > r^2 / theta^2 = open2[l].  theta = 0 gives infinity: no
 * cell is ever accepted (the exact sum).                                   */
static inline void open_distances(double side, double theta, int levels, double *open2) {
  for (int l = 0; l <= levels; l++) {
    double s = side / (double)((int64_t)1 << l);
    open2[l] = 2.0 * s * s / (theta * theta);
  }
}

/* ---- The two kinds of contribution ------------------------------------- */

/* A far cell: its N points act as one at the center of mass, (dx, dy) away. */
static inline void bh_add_cell(bh_sum_t *s, double dx, double dy, double d2, double N) {
  double q = 1.0 / (1.0 + d2);
  double Nq = N * q;
  s->z += Nq;
  s->fx += Nq * q * dx;
  s->fy += Nq * q * dy;
}

/* The points lo .. hi-1 of Ys, one by one. If the point itself is among
 * them it adds 0 to the force and exactly 1 to z: the caller takes it out. */
static inline void bh_add_points(bh_sum_t *s, double xi, double yi,
                                 const double *Ys, int64_t lo, int64_t hi) {
  double fx = 0.0, fy = 0.0, z = 0.0;
  for (int64_t k = lo; k < hi; k++) {
    double dx = xi - Ys[2 * k], dy = yi - Ys[2 * k + 1];
    double q = 1.0 / (1.0 + dx * dx + dy * dy);
    z += q;
    fx += q * q * dx;
    fy += q * q * dy;
  }
  s->fx += fx; s->fy += fy; s->z += z;
}

/* The exact sum for one point: against all n points, given as two arrays
 * (x and y apart, so that the compiler can take 4 points at a time: the
 * `omp simd` line allows it to reorder the three sums). The point itself is
 * among them: it adds 0 to the force and exactly 1 to z, taken out here.   */
static inline bh_sum_t direct_point(double xi, double yi,
                                    const double *x, const double *y, int64_t n) {
  double fx = 0.0, fy = 0.0, z = 0.0;
  #pragma omp simd reduction(+:fx, fy, z)
  for (int64_t k = 0; k < n; k++) {
    double dx = xi - x[k], dy = yi - y[k];
    double q = 1.0 / (1.0 + dx * dx + dy * dy);
    z += q;
    fx += q * q * dx;
    fy += q * q * dy;
  }
  return (bh_sum_t){fx, fy, z - 1.0};
}

#define BH_STACK 128   /* at most 3 cells waiting per level, plus one */

/* ---- The walk for one point: fixed-depth tree -------------------------- */

/* Point i (in sorted order). m: a cell with at most m points is summed
 * directly instead of being opened (m = 0: always go down to the leaves). */
static inline bh_sum_t ftree_point(const ftree_t *T, const double *open2, int m, int64_t i) {
  const cell_t *cell = T->cell;
  const double *Ys = T->Ys;
  double xi = Ys[2 * i], yi = Ys[2 * i + 1];
  bh_sum_t s = {0.0, 0.0, 0.0};

  if (T->L == 0 || cell[0].count <= m) {            /* the root is a leaf */
    bh_add_points(&s, xi, yi, Ys, 0, T->n);
    s.z -= 1.0;
    return s;
  }
  int32_t cells[BH_STACK];       /* cells to open ...   */
  int levels[BH_STACK];          /* ... and their level */
  int top = 0;
  cells[top] = 0; levels[top] = 0; top++;

  while (top > 0) {
    top--;
    int32_t first = 4 * cells[top] + 1;   /* its four children, side by side */
    int lc = levels[top] + 1;
    for (int q = 0; q < 4; q++) {
      const cell_t *C = &cell[first + q];
      if (C->count == 0) continue;
      double dx = xi - C->cx, dy = yi - C->cy;
      double d2 = dx * dx + dy * dy;
      if (d2 > open2[lc]) {                          /* far: one body       */
        bh_add_cell(&s, dx, dy, d2, (double)C->count);
      } else if (lc == T->L || C->count <= m) {      /* near, a leaf: direct */
        bh_add_points(&s, xi, yi, Ys, C->start, C->start + C->count);
        if (C->start <= i && i < C->start + C->count) s.z -= 1.0;
      } else {                                       /* near: open it later  */
        cells[top] = first + q; levels[top] = lc; top++;
      }
    }
  }
  return s;
}

/* ---- The walk for one point: adaptive tree ----------------------------- */

static inline bh_sum_t atree_point(const atree_t *T, const double *open2, int64_t i) {
  const node_t *node = T->node;
  const double *Ys = T->Ys;
  double xi = Ys[2 * i], yi = Ys[2 * i + 1];
  bh_sum_t s = {0.0, 0.0, 0.0};

  if (node[0].child < 0) {                           /* the root is a leaf */
    bh_add_points(&s, xi, yi, Ys, 0, T->n);
    s.z -= 1.0;
    return s;
  }
  int32_t nodes[BH_STACK];       /* nodes to open */
  int top = 0;
  nodes[top++] = 0;

  while (top > 0) {
    int32_t first = node[nodes[--top]].child;        /* its four children */
    for (int q = 0; q < 4; q++) {
      const node_t *C = &node[first + q];
      if (C->count == 0) continue;
      double dx = xi - C->cx, dy = yi - C->cy;
      double d2 = dx * dx + dy * dy;
      if (d2 > open2[C->level]) {
        bh_add_cell(&s, dx, dy, d2, (double)C->count);
      } else if (C->child < 0) {
        bh_add_points(&s, xi, yi, Ys, C->start, C->start + C->count);
        if (C->start <= i && i < C->start + C->count) s.z -= 1.0;
      } else {
        nodes[top++] = first + q;
      }
    }
  }
  return s;
}

#endif
