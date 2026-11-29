/* Prototype (not in the repo): test the 4 children of a cell together, with AVX2.
 *   A: the walk of the repo (ftree_walk)
 *   B: 4 children at once; leaves summed one point at a time
 *   C: B + leaves summed 4 points at a time (coordinates in two arrays) */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "data.h"
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double cx[4], cy[4], N[4]; int32_t start[4], count[4]; } quad_t;   /* 128 bytes */

static quad_t *make_quads(const ftree_t *T) {
  int64_t ninner = (((int64_t)1 << (2 * T->L)) - 1) / 3;
  quad_t *Q = aligned_alloc(64, (size_t)(ninner > 0 ? ninner : 1) * sizeof *Q);
  for (int64_t g = 0; g < ninner; g++)
    for (int c = 0; c < 4; c++) {
      const cell_t *C = &T->cell[4 * g + 1 + c];
      Q[g].cx[c] = C->count ? C->cx : 0.0; Q[g].cy[c] = C->count ? C->cy : 0.0;
      Q[g].N[c] = (double)C->count; Q[g].start[c] = C->start; Q[g].count[c] = C->count;
    }
  return Q;
}

static const int64_t TAIL[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

static inline bh_sum_t point4(const quad_t *quad, const ftree_t *T, const double *xs, const double *ys,
                              const double *open2, int m, int64_t i, int vec_leaves) {
  const double *Ys = T->Ys;
  double x = Ys[2 * i], y = Ys[2 * i + 1];
  bh_sum_t s = {0.0, 0.0, 0.0};
  if (T->L == 0 || T->cell[0].count <= m) { bh_add_points(&s, x, y, Ys, 0, T->n); s.z -= 1.0; return s; }
  const __m256d xi = _mm256_set1_pd(x), yi = _mm256_set1_pd(y), one = _mm256_set1_pd(1.0);
  __m256d fx = _mm256_setzero_pd(), fy = _mm256_setzero_pd(), z = _mm256_setzero_pd();
  int32_t cells[BH_STACK]; int levels[BH_STACK]; int top = 0;
  cells[top] = 0; levels[top] = 0; top++;
  while (top > 0) {
    top--;
    int32_t g = cells[top]; int lc = levels[top] + 1;
    const quad_t *Q = &quad[g];
    __m256d dx = _mm256_sub_pd(xi, _mm256_load_pd(Q->cx)), dy = _mm256_sub_pd(yi, _mm256_load_pd(Q->cy));
    __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
    __m256d N = _mm256_load_pd(Q->N);
    __m256d far = _mm256_cmp_pd(d2, _mm256_set1_pd(open2[lc]), _CMP_GT_OQ);
    __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));
    __m256d Nq = _mm256_mul_pd(_mm256_and_pd(N, far), q);
    __m256d f = _mm256_mul_pd(Nq, q);
    z = _mm256_add_pd(z, Nq);
    fx = _mm256_add_pd(fx, _mm256_mul_pd(f, dx));
    fy = _mm256_add_pd(fy, _mm256_mul_pd(f, dy));
    int near = _mm256_movemask_pd(_mm256_andnot_pd(far, _mm256_cmp_pd(N, _mm256_setzero_pd(), _CMP_GT_OQ)));
    while (near) {
      int c = __builtin_ctz(near); near &= near - 1;
      int32_t st = Q->start[c], cnt = Q->count[c];
      if (lc == T->L || cnt <= m) {
        if (vec_leaves) {
          for (int32_t k = st; k < st + cnt; k += 4) {
            int rem = st + cnt - k;
            __m256d ex = _mm256_sub_pd(xi, _mm256_loadu_pd(xs + k)), ey = _mm256_sub_pd(yi, _mm256_loadu_pd(ys + k));
            __m256d e2 = _mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey));
            __m256d r = _mm256_div_pd(one, _mm256_add_pd(one, e2));
            if (rem < 4) r = _mm256_and_pd(r, _mm256_castsi256_pd(_mm256_loadu_si256((const __m256i *)(TAIL + 4 - rem))));
            __m256d r2 = _mm256_mul_pd(r, r);
            z = _mm256_add_pd(z, r);
            fx = _mm256_add_pd(fx, _mm256_mul_pd(r2, ex));
            fy = _mm256_add_pd(fy, _mm256_mul_pd(r2, ey));
          }
        } else {
          bh_add_points(&s, x, y, Ys, st, st + cnt);
        }
        if (st <= i && i < st + cnt) s.z -= 1.0;
      } else { cells[top] = 4 * g + 1 + c; levels[top] = lc; top++; }
    }
  }
  double t[4];
  _mm256_storeu_pd(t, fx); s.fx += (t[0] + t[1]) + (t[2] + t[3]);
  _mm256_storeu_pd(t, fy); s.fy += (t[0] + t[1]) + (t[2] + t[3]);
  _mm256_storeu_pd(t, z);  s.z  += (t[0] + t[1]) + (t[2] + t[3]);
  return s;
}

static void walk4(const quad_t *quad, const ftree_t *T, const double *xs, const double *ys,
                  double theta, int m, int vec_leaves, double *Frep, double *Z) {
  double open2[32]; open_distances(T->side, theta, T->L, open2);
  double zsum = 0.0;
  for (int64_t i = 0; i < T->n; i++) {
    bh_sum_t s = point4(quad, T, xs, ys, open2, m, i, vec_leaves);
    int64_t o = T->perm[i]; Frep[2 * o] = s.fx; Frep[2 * o + 1] = s.fy; zsum += s.z;
  }
  for (int64_t k = 0; k < 2 * T->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}

#define TIME(best, ...) do { best = 1e30; for (int r = 0; r < 7; r++) { double t0 = now(); __VA_ARGS__; double t = now() - t0; if (t < best) best = t; } } while (0)

int main(int argc, char **argv) {
  state_t S; ref_t R;
  if (argc < 4 || read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;
  int L = atoi(argv[2]), m = atoi(argv[3]); int64_t n = S.n;
  ftree_t T = {0};
  ftree_build(&T, S.Y0, n, L); ftree_centers(&T);
  double *FA = malloc(2 * n * 8), *FB = malloc(2 * n * 8), *FC = malloc(2 * n * 8), ZA, ZB, ZC, tA, tB, tC, tq, ts;
  double *xs = malloc((n + 4) * 8), *ys = malloc((n + 4) * 8);
  quad_t *quad = NULL;
  TIME(tq, { free(quad); quad = make_quads(&T); });
  TIME(ts, { for (int64_t p = 0; p < n; p++) { xs[p] = T.Ys[2 * p]; ys[p] = T.Ys[2 * p + 1]; } });
  for (int k = 0; k < 4; k++) xs[n + k] = ys[n + k] = 0.0;
  TIME(tA, ftree_walk(&T, S.theta, m, FA, &ZA));
  TIME(tB, walk4(quad, &T, xs, ys, S.theta, m, 0, FB, &ZB));
  TIME(tC, walk4(quad, &T, xs, ys, S.theta, m, 1, FC, &ZC));
  printf("%-22s L=%d m=%-3d | A %8.2f  B %8.2f (%.2fx)  C %8.2f (%.2fx) ms | extra: quads %.2f, xs/ys %.2f ms\n",
         argv[1] + 5, L, m, 1e3 * tA, 1e3 * tB, tA / tB, 1e3 * tC, tA / tC, 1e3 * tq, 1e3 * ts);
  printf("%-22s   B vs A: F %.1e Z %.1e | C vs A: F %.1e Z %.1e | C vs ref: F %.2e Z %.2e\n", "",
         rel_max_err(FB, FA, 2 * n), fabs(ZB - ZA) / ZA, rel_max_err(FC, FA, 2 * n), fabs(ZC - ZA) / ZA,
         rel_max_err(FC, R.Frep, 2 * n), fabs(ZC - R.Z) / R.Z);
  return 0;
}
