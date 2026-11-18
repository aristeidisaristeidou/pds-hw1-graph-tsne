/* bh.h -- Barnes-Hut: the work for ONE point, the same in every version and
 * for both trees, plus the helpers both trees use to build. static inline,
 * like kernels.h. See tsne.h for the layout of the tree (quads).
 *
 * The walk tests the four children of a cell at once with AVX2 instructions
 * (_mm256_*: 4 doubles in one register). Measured: twice as fast as testing
 * them one by one, sequentially and with 16 threads.
 */
#ifndef BH_H
#define BH_H
#include "tsne.h"
#include <immintrin.h>
#include <math.h>

#ifndef __AVX2__
#error "the walk needs AVX2: build with -march=native on an x86-64 CPU that has it"
#endif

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

/* The center of mass of a cell from its four children (all in quad Q). */
static inline void merge_children(const bhquad_t *Q, int32_t *count, double *cx, double *cy) {
  int32_t c = Q->count[0] + Q->count[1] + Q->count[2] + Q->count[3];
  double sx = 0.0, sy = 0.0;
  for (int k = 0; k < 4; k++) {
    sx += (double)Q->count[k] * Q->cx[k];
    sy += (double)Q->count[k] * Q->cy[k];
  }
  *count = c;
  *cx = c > 0 ? sx / (double)c : 0.0;
  *cy = c > 0 ? sy / (double)c : 0.0;
}

/* The center of mass of the points lo .. lo+count-1. */
static inline void center_of_points(const double *xs, const double *ys, int64_t lo,
                                    int64_t count, double *cx, double *cy) {
  double sx = 0.0, sy = 0.0;
  for (int64_t p = lo; p < lo + count; p++) { sx += xs[p]; sy += ys[p]; }
  *cx = count > 0 ? sx / (double)count : 0.0;
  *cy = count > 0 ? sy / (double)count : 0.0;
}

/* ---- The walk for one point -------------------------------------------- */

#define BH_STACK 128   /* quads waiting: at most 3 per level, plus 4 */

/* All-ones in the first r lanes (r = 0..4): TAIL + 4 - r. */
static const int64_t BH_TAIL[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

/* The points st .. st+cnt-1, four at a time: every lane takes one point.
 * Reads up to 3 points past the end (xs, ys have 4 zeros after the last
 * point); the mask makes them add nothing. */
static inline void bh_add_points4(__m256d *fx, __m256d *fy, __m256d *z,
                                  __m256d xi, __m256d yi,
                                  const double *xs, const double *ys, int64_t st, int64_t cnt) {
  const __m256d one = _mm256_set1_pd(1.0);
  for (int64_t k = st; k < st + cnt; k += 4) {
    __m256d dx = _mm256_sub_pd(xi, _mm256_loadu_pd(xs + k));
    __m256d dy = _mm256_sub_pd(yi, _mm256_loadu_pd(ys + k));
    __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
    __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));   /* (1 + d^2)^-1 */
    int64_t left = st + cnt - k;
    if (left < 4)
      q = _mm256_and_pd(q, _mm256_castsi256_pd(
                               _mm256_loadu_si256((const __m256i *)(BH_TAIL + 4 - left))));
    __m256d q2 = _mm256_mul_pd(q, q);
    *z = _mm256_add_pd(*z, q);
    *fx = _mm256_add_pd(*fx, _mm256_mul_pd(q2, dx));
    *fy = _mm256_add_pd(*fy, _mm256_mul_pd(q2, dy));
  }
}

static inline double bh_hsum(__m256d v) {
  double t[4];
  _mm256_storeu_pd(t, v);
  return (t[0] + t[1]) + (t[2] + t[3]);
}

/* Point i (in sorted order). Each lane of fx, fy, z gathers its own partial
 * sums; they are added together at the end. */
static inline bh_sum_t bh_point(const bhtree_t *B, const double *open2, int64_t i) {
  const __m256d xi = _mm256_set1_pd(B->xs[i]), yi = _mm256_set1_pd(B->ys[i]);
  const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
  __m256d fx = zero, fy = zero, z = zero;

  if (B->root_leaf) {
    bh_add_points4(&fx, &fy, &z, xi, yi, B->xs, B->ys, 0, B->n);
  } else {
    int32_t stack[BH_STACK];     /* quads to visit */
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
      const bhquad_t *Q = &B->quad[stack[--top]];
      /* The four children at once: distance to each center of mass. */
      __m256d dx = _mm256_sub_pd(xi, _mm256_load_pd(Q->cx));
      __m256d dy = _mm256_sub_pd(yi, _mm256_load_pd(Q->cy));
      __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
      __m256d N = _mm256_cvtepi32_pd(_mm_load_si128((const __m128i *)Q->count));
      /* far: all ones in the lanes whose child is far enough */
      __m256d far = _mm256_cmp_pd(d2, _mm256_set1_pd(open2[Q->level]), _CMP_GT_OQ);
      /* The far children act as one body each: N (1+d^2)^-1 to z and
       * N (1+d^2)^-2 (y_i - y_cell) to the force; the others add 0. */
      __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));
      __m256d Nq = _mm256_mul_pd(_mm256_and_pd(N, far), q);
      __m256d f = _mm256_mul_pd(Nq, q);
      z = _mm256_add_pd(z, Nq);
      fx = _mm256_add_pd(fx, _mm256_mul_pd(f, dx));
      fy = _mm256_add_pd(fy, _mm256_mul_pd(f, dy));
      /* The near, non-empty children: one bit each in `near`. */
      int near = _mm256_movemask_pd(_mm256_andnot_pd(far, _mm256_cmp_pd(N, zero, _CMP_GT_OQ)));
      while (near) {
        int c = __builtin_ctz(near);             /* the lowest bit set */
        near &= near - 1;
        if (Q->next[c] >= 0) stack[top++] = Q->next[c];          /* open it */
        else bh_add_points4(&fx, &fy, &z, xi, yi, B->xs, B->ys,   /* direct  */
                            Q->start[c], Q->count[c]);
      }
    }
  }
  /* The point itself was summed once, in its own leaf: it added 0 to the
   * force and exactly 1 to z. */
  return (bh_sum_t){bh_hsum(fx), bh_hsum(fy), bh_hsum(z) - 1.0};
}

/* ---- The exact sum: point i against the points k > i ------------------- *
 * Every pair once: returns what i gets from the points after it, and gives
 * each of them the opposite force (gx[k], gy[k] -= ...). z counts every pair
 * once; Z is twice the sum over i. Coordinates in two arrays, so that the
 * compiler can take 4 points at a time (`omp simd` allows the reordering).  */
static inline bh_sum_t direct_pairs_row(int64_t i, const double *x, const double *y,
                                        int64_t n, double *gx, double *gy) {
  double xi = x[i], yi = y[i], fx = 0.0, fy = 0.0, z = 0.0;
  #pragma omp simd reduction(+:fx, fy, z)
  for (int64_t k = i + 1; k < n; k++) {
    double dx = xi - x[k], dy = yi - y[k];
    double q = 1.0 / (1.0 + dx * dx + dy * dy);
    double ax = q * q * dx, ay = q * q * dy;
    z += q;
    fx += ax; fy += ay;
    gx[k] -= ax; gy[k] -= ay;
  }
  return (bh_sum_t){fx, fy, z};
}

#endif
