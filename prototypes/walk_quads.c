/* walk_quads.c -- prototype, NOT part of the repository.
 *
 * The Barnes-Hut walk with the 4 children of a cell tested together (AVX2)
 * and the leaves summed 4 points at a time, on BOTH trees, sequential and
 * with OpenMP threads, against the scalar walks of the repository.
 *
 * Both trees are turned into the same "quads": for every cell that is opened,
 * the four children side by side (128 bytes). The walk over quads is then the
 * same code for both trees; only build + centers + quads differ.
 *
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -Isrc/common -Istarter \
 *       -o ../prototypes/walk_quads ../prototypes/walk_quads.c \
 *       src/seq/tree_fixed.c src/seq/tree_adaptive.c src/common/check.c \
 *       starter/data.c -lmatio -lm
 *   ../prototypes/walk_quads data/com-Amazon [reps]
 */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "data.h"
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The four children of one cell: 128 bytes, two cache lines. */
typedef struct {
  double cx[4], cy[4];   /* centers of mass                                  */
  int32_t count[4];      /* number of points (0: empty child)                */
  int32_t start[4];      /* first point, in the sorted order                 */
  int32_t next[4];       /* the quad of the child's own children; -1: a leaf */
  int32_t level;         /* the level of the four children                   */
  int32_t pad[3];
} quad_t;

static void *xalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

/* Fixed tree: quad g holds the children 4g+1..4g+4 of cell g, for every cell
 * above the leaves. A child is opened only if it is above level L and has
 * more than m points; its own quad is then its cell number. */
static quad_t *fixed_quads(const ftree_t *T, int m, int64_t *nquad, quad_t *Q) {
  int64_t nq = (((int64_t)1 << (2 * T->L)) - 1) / 3;
  if (!Q) Q = xalloc((size_t)(nq > 0 ? nq : 1) * sizeof *Q);
  for (int l = 0; l < T->L; l++) {
    int64_t first = (((int64_t)1 << (2 * l)) - 1) / 3, count = (int64_t)1 << (2 * l);
    for (int64_t g = first; g < first + count; g++) {
      Q[g].level = l + 1;
      for (int c = 0; c < 4; c++) {
        const cell_t *C = &T->cell[4 * g + 1 + c];
        Q[g].cx[c] = C->count ? C->cx : 0.0;
        Q[g].cy[c] = C->count ? C->cy : 0.0;
        Q[g].count[c] = C->count;
        Q[g].start[c] = C->start;
        Q[g].next[c] = (l + 1 < T->L && C->count > m) ? (int32_t)(4 * g + 1 + c) : -1;
      }
    }
  }
  *nquad = nq;
  return Q;
}

/* Adaptive tree: the children of a node are 4 consecutive nodes starting at
 * 1 + 4k; quad k holds them. */
static quad_t *adaptive_quads(const atree_t *T, int64_t *nquad, quad_t *Q) {
  int64_t nq = (T->nnode - 1) / 4;
  if (!Q) Q = xalloc((size_t)(nq > 0 ? nq : 1) * sizeof *Q);
  for (int64_t k = 0; k < nq; k++) {
    Q[k].level = T->node[1 + 4 * k].level;
    for (int c = 0; c < 4; c++) {
      const node_t *C = &T->node[1 + 4 * k + c];
      Q[k].cx[c] = C->count ? C->cx : 0.0;
      Q[k].cy[c] = C->count ? C->cy : 0.0;
      Q[k].count[c] = C->count;
      Q[k].start[c] = C->start;
      Q[k].next[c] = C->child < 0 ? -1 : (C->child - 1) / 4;
    }
  }
  *nquad = nq;
  return Q;
}

static const int64_t TAIL[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

/* The points st .. st+cnt-1, 4 at a time; xs, ys are padded with 4 zeros. */
static inline void leaf4(__m256d *fx, __m256d *fy, __m256d *z, __m256d xi, __m256d yi,
                         const double *xs, const double *ys, int64_t st, int64_t cnt) {
  const __m256d one = _mm256_set1_pd(1.0);
  for (int64_t k = st; k < st + cnt; k += 4) {
    int64_t rem = st + cnt - k;
    __m256d ex = _mm256_sub_pd(xi, _mm256_loadu_pd(xs + k));
    __m256d ey = _mm256_sub_pd(yi, _mm256_loadu_pd(ys + k));
    __m256d e2 = _mm256_add_pd(_mm256_mul_pd(ex, ex), _mm256_mul_pd(ey, ey));
    __m256d r = _mm256_div_pd(one, _mm256_add_pd(one, e2));
    if (rem < 4)
      r = _mm256_and_pd(r, _mm256_castsi256_pd(_mm256_loadu_si256((const __m256i *)(TAIL + 4 - rem))));
    __m256d r2 = _mm256_mul_pd(r, r);
    *z = _mm256_add_pd(*z, r);
    *fx = _mm256_add_pd(*fx, _mm256_mul_pd(r2, ex));
    *fy = _mm256_add_pd(*fy, _mm256_mul_pd(r2, ey));
  }
}

static inline double hsum(__m256d v) {
  double t[4];
  _mm256_storeu_pd(t, v);
  return (t[0] + t[1]) + (t[2] + t[3]);
}

static inline bh_sum_t quad_point(const quad_t *quad, int root_leaf, const double *xs,
                                  const double *ys, int64_t n, const double *open2, int64_t i) {
  const __m256d xi = _mm256_set1_pd(xs[i]), yi = _mm256_set1_pd(ys[i]);
  const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
  __m256d fx = zero, fy = zero, z = zero;
  if (root_leaf) {
    leaf4(&fx, &fy, &z, xi, yi, xs, ys, 0, n);
  } else {
    int32_t stack[BH_STACK];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
      const quad_t *Q = &quad[stack[--top]];
      __m256d dx = _mm256_sub_pd(xi, _mm256_load_pd(Q->cx));
      __m256d dy = _mm256_sub_pd(yi, _mm256_load_pd(Q->cy));
      __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
      __m256d N = _mm256_cvtepi32_pd(_mm_load_si128((const __m128i *)Q->count));
      __m256d far = _mm256_cmp_pd(d2, _mm256_set1_pd(open2[Q->level]), _CMP_GT_OQ);
      __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));
      __m256d Nq = _mm256_mul_pd(_mm256_and_pd(N, far), q);   /* 0 unless far */
      __m256d f = _mm256_mul_pd(Nq, q);
      z = _mm256_add_pd(z, Nq);
      fx = _mm256_add_pd(fx, _mm256_mul_pd(f, dx));
      fy = _mm256_add_pd(fy, _mm256_mul_pd(f, dy));
      int near = _mm256_movemask_pd(_mm256_andnot_pd(far, _mm256_cmp_pd(N, zero, _CMP_GT_OQ)));
      while (near) {
        int c = __builtin_ctz(near);
        near &= near - 1;
        if (Q->next[c] >= 0) { stack[top++] = Q->next[c]; continue; }
        leaf4(&fx, &fy, &z, xi, yi, xs, ys, Q->start[c], Q->count[c]);
      }
    }
  }
  /* The point itself was summed once, in its own leaf: 0 force, 1 in z. */
  return (bh_sum_t){hsum(fx), hsum(fy), hsum(z) - 1.0};
}

/* ---- The walks, with threads ------------------------------------------- */

static double finish(double *F, int64_t n, double z) {
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * n; k++) F[k] /= z;
  return z;
}

static double walk_fixed_scalar(const ftree_t *T, const double *open2, int m, double *F) {
  double z = 0.0;
  #pragma omp parallel for schedule(dynamic, 256) reduction(+:z)
  for (int64_t i = 0; i < T->n; i++) {
    bh_sum_t s = ftree_point(T, open2, m, i);
    int64_t o = T->perm[i];
    F[2 * o] = s.fx; F[2 * o + 1] = s.fy; z += s.z;
  }
  return finish(F, T->n, z);
}

static double walk_adaptive_scalar(const atree_t *T, const double *open2, double *F) {
  double z = 0.0;
  #pragma omp parallel for schedule(dynamic, 256) reduction(+:z)
  for (int64_t i = 0; i < T->n; i++) {
    bh_sum_t s = atree_point(T, open2, i);
    int64_t o = T->perm[i];
    F[2 * o] = s.fx; F[2 * o + 1] = s.fy; z += s.z;
  }
  return finish(F, T->n, z);
}

static double walk_quads(const quad_t *Q, int root_leaf, const double *xs, const double *ys,
                         const int32_t *perm, int64_t n, const double *open2, double *F) {
  double z = 0.0;
  #pragma omp parallel for schedule(dynamic, 256) reduction(+:z)
  for (int64_t i = 0; i < n; i++) {
    bh_sum_t s = quad_point(Q, root_leaf, xs, ys, n, open2, i);
    int64_t o = perm[i];
    F[2 * o] = s.fx; F[2 * o + 1] = s.fy; z += s.z;
  }
  return finish(F, n, z);
}

/* ---- What the machine itself gives: pure arithmetic in L1, per thread --- */

static double CX[1024], CY[1024];
static double calibrate(void) {
  double acc = 0.0;
  #pragma omp parallel for schedule(dynamic, 16) reduction(+:acc)
  for (int u = 0; u < 2048; u++)
    for (int r = 0; r < 64; r++) {
      bh_sum_t s = direct_point(CX[(u + r) & 1023], CY[r], CX, CY, 1024);
      acc += s.z;
    }
  return acc;
}

/* ---- The experiment ----------------------------------------------------- */

#define NV 8
static const char *NAME[NV] = {"F1 m16", "F4 m16", "F4 m32", "F4 m64",
                               "A1 m16", "A4 m16", "A4 m32", "A4 m64"};
static const int MS[3] = {16, 32, 64};
static ftree_t FT;
static atree_t AT[3];
static quad_t *FQ[3], *AQ[3];
static double *FX, *FY, *AX[3], *AY[3];
static double open2F[64], open2A[64];
static int64_t N;

static void split_coords(const double *Ys, int64_t n, double **xs, double **ys) {
  *xs = xalloc((size_t)(n + 4) * sizeof(double));
  *ys = xalloc((size_t)(n + 4) * sizeof(double));
  for (int64_t p = 0; p < n; p++) { (*xs)[p] = Ys[2 * p]; (*ys)[p] = Ys[2 * p + 1]; }
  for (int k = 0; k < 4; k++) (*xs)[n + k] = (*ys)[n + k] = 0.0;
}

static double run(int v, double *F) {
  if (v == 0) return walk_fixed_scalar(&FT, open2F, 16, F);
  if (v <= 3) {
    int k = v - 1, root_leaf = FT.L == 0 || FT.cell[0].count <= MS[k];
    return walk_quads(FQ[k], root_leaf, FX, FY, FT.perm, N, open2F, F);
  }
  if (v == 4) return walk_adaptive_scalar(&AT[0], open2A, F);
  int k = v - 5;
  return walk_quads(AQ[k], AT[k].node[0].child < 0, AX[k], AY[k], AT[k].perm, N, open2A, F);
}

int main(int argc, char **argv) {
  state_t S; ref_t R;
  if (argc < 2 || read_state(argv[1], &S) || read_ref(argv[1], &R)) {
    fprintf(stderr, "usage: %s data/<graph> [reps]\n", argv[0]);
    return 1;
  }
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  int64_t n = N = S.n;
  int L = 1;
  while (L < 12 && ((int64_t)4 << (2 * L)) < n) L++;
  for (int k = 0; k < 1024; k++) { CX[k] = 0.01 * k; CY[k] = 0.02 * (k % 97); }

  /* Trees, quads, coordinates: sequential, timed once (setup cost). */
  double t0, t_fixed, t_fq[3], t_at[3], t_aq[3], t_split;
  int64_t nq;
  t0 = now(); ftree_build(&FT, S.Y0, n, L); ftree_centers(&FT); t_fixed = now() - t0;
  for (int k = 0; k < 3; k++) { t0 = now(); FQ[k] = fixed_quads(&FT, MS[k], &nq, NULL); t_fq[k] = now() - t0; }
  int64_t fixed_quads_n = nq;
  t0 = now(); split_coords(FT.Ys, n, &FX, &FY); t_split = now() - t0;
  int64_t adaptive_quads_n[3];
  for (int k = 0; k < 3; k++) {
    t0 = now(); atree_build(&AT[k], S.Y0, n, MS[k], 16); atree_centers(&AT[k]); t_at[k] = now() - t0;
    t0 = now(); AQ[k] = adaptive_quads(&AT[k], &adaptive_quads_n[k], NULL); t_aq[k] = now() - t0;
    split_coords(AT[k].Ys, n, &AX[k], &AY[k]);
  }
  /* The same again, into the memory already there (as the next iteration of
   * t-SNE would): best of 5. The first time above also pays for the first
   * touch of every page. */
  double w_fixed = 1e300, w_fq = 1e300, w_at = 1e300, w_aq = 1e300, t;
  for (int r = 0; r < 5; r++) {
    t0 = now(); ftree_build(&FT, S.Y0, n, L); ftree_centers(&FT); t = now() - t0; if (t < w_fixed) w_fixed = t;
    t0 = now(); fixed_quads(&FT, 16, &nq, FQ[0]); t = now() - t0; if (t < w_fq) w_fq = t;
    t0 = now(); atree_build(&AT[0], S.Y0, n, 16, 16); atree_centers(&AT[0]); t = now() - t0; if (t < w_at) w_at = t;
    t0 = now(); adaptive_quads(&AT[0], &nq, AQ[0]); t = now() - t0; if (t < w_aq) w_aq = t;
  }
  printf("setup, m = 16, first time -> again in the same memory (ms): fixed build+centers %.2f -> %.2f, "
         "quads %.2f -> %.2f | adaptive build+centers %.2f -> %.2f, quads %.2f -> %.2f\n",
         1e3 * t_fixed, 1e3 * w_fixed, 1e3 * t_fq[0], 1e3 * w_fq, 1e3 * t_at[0], 1e3 * w_at,
         1e3 * t_aq[0], 1e3 * w_aq);
  if (argc > 3) return 0;      /* setup only */
  open_distances(FT.side, S.theta, FT.L, open2F);
  open_distances(AT[0].side, S.theta, 16, open2A);

  printf("== %s: n = %lld, theta = %g; fixed L = %d (%lld quads, %.1f MB); adaptive D = 16\n",
         argv[1], (long long)n, S.theta, L, (long long)fixed_quads_n,
         fixed_quads_n * 128.0 / 1e6);
  printf("setup, sequential (ms): fixed build+centers %.2f, quads m16/32/64 %.2f/%.2f/%.2f, "
         "x[] y[] %.2f\n", 1e3 * t_fixed, 1e3 * t_fq[0], 1e3 * t_fq[1], 1e3 * t_fq[2], 1e3 * t_split);
  for (int k = 0; k < 3; k++)
    printf("                        adaptive m=%d: build+centers %.2f, quads %.2f (%lld quads, %.1f MB)\n",
           MS[k], 1e3 * t_at[k], 1e3 * t_aq[k], (long long)adaptive_quads_n[k],
           adaptive_quads_n[k] * 128.0 / 1e6);

  double *F[NV], Z[NV];
  for (int v = 0; v < NV; v++) F[v] = xalloc(2 * (size_t)n * sizeof(double));

  const int P[] = {1, 2, 4, 8, 16};
  double best[5][NV], cal[5];
  volatile double sink = 0.0;
  for (int pi = 0; pi < 5; pi++) {
    omp_set_num_threads(P[pi]);
    cal[pi] = 1e300;
    for (int v = 0; v < NV; v++) best[pi][v] = 1e300;
    for (int r = 0; r < reps; r++) {           /* variants interleaved: fair under drift */
      t0 = now(); sink += calibrate(); double t = now() - t0;
      if (t < cal[pi]) cal[pi] = t;
      for (int v = 0; v < NV; v++) {
        t0 = now(); Z[v] = run(v, F[v]); t = now() - t0;
        if (t < best[pi][v]) best[pi][v] = t;
      }
    }
    if (pi == 0) {
      printf("correctness, rel. difference from F1 m16 (F, Z) and from the reference (F, Z):\n");
      for (int v = 0; v < NV; v++)
        printf("  %s: %.1e %.1e | ref %.2e %.2e\n", NAME[v], rel_max_err(F[v], F[0], 2 * n),
               fabs(Z[v] - Z[0]) / Z[0], rel_max_err(F[v], R.Frep, 2 * n), fabs(Z[v] - R.Z) / R.Z);
    }
  }
  printf("walk, ms (best of %d; F = fixed, A = adaptive, 1 = scalar as in the repo, 4 = quads + AVX2)\n", reps);
  printf("   p |");
  for (int v = 0; v < NV; v++) printf(" %8s", NAME[v]);
  printf("\n");
  for (int pi = 0; pi < 5; pi++) {
    printf("  %2d |", P[pi]);
    for (int v = 0; v < NV; v++) printf(" %8.2f", 1e3 * best[pi][v]);
    printf("\n");
  }
  printf("speedup over its own p = 1   (machine: pure arithmetic in L1, the ceiling)\n");
  printf("   p | machine |");
  for (int v = 0; v < NV; v++) printf(" %8s", NAME[v]);
  printf("\n");
  for (int pi = 0; pi < 5; pi++) {
    printf("  %2d | %6.2fx |", P[pi], cal[0] / cal[pi]);
    for (int v = 0; v < NV; v++) printf(" %7.2fx", best[0][v] / best[pi][v]);
    printf("\n");
  }
  return sink == 42.0;
}
