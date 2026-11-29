/* direct_parallel.c -- prototype: the exact O(n^2) repulsion in parallel
 * (OpenMP), two ways. NOT part of the repository. From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -I../prototypes -Isrc/common -Istarter \
 *       -o ../prototypes/direct_parallel ../prototypes/direct_parallel.c \
 *       src/common/check.c starter/data.c -lmatio -lm
 *   ../prototypes/direct_parallel data/k49_norm_10NN                                 */
#include "proto_common.h"
#include "tsne.h"
#include "data.h"
#include <math.h>
#undef TIME
#define TIME(best, ...) do { best = 1e30; for (int r_ = 0; r_ < 3; r_++) { double t0_ = now(); __VA_ARGS__; double t_ = now() - t0_; if (t_ < best) best = t_; } } while (0)
/* C: every point against all (the repo); two arrays; simd inside, threads outside */
static void dC(const double *x, const double *y, int64_t n, double *F, double *Z) {
  double zs = 0;
  #pragma omp parallel for schedule(static) reduction(+:zs)
  for (int64_t i = 0; i < n; i++) { double xi = x[i], yi = y[i], fx = 0, fy = 0, z = 0;
    #pragma omp simd reduction(+:fx,fy,z)
    for (int64_t k = 0; k < n; k++) { double dx = xi - x[k], dy = yi - y[k], q = 1.0 / (1.0 + dx*dx + dy*dy); z += q; fx += q*q*dx; fy += q*q*dy; }
    F[2*i] = fx; F[2*i+1] = fy; zs += z - 1.0; }
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2*n; k++) F[k] /= zs;
  *Z = zs; }
/* E: each pair once; every thread has its own force arrays, added at the end */
static void dE(const double *x, const double *y, int64_t n, double *F, double *Z, double *buf, int p) {
  double zs = 0; memset(buf, 0, (size_t)2 * n * p * 8);
  #pragma omp parallel num_threads(p) reduction(+:zs)
  { double *gxs = buf + (size_t)2 * n * omp_get_thread_num(), *gys = gxs + n;
    #pragma omp for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) { double xi = x[i], yi = y[i], fx = 0, fy = 0, z = 0;
      #pragma omp simd reduction(+:fx,fy,z)
      for (int64_t k = i + 1; k < n; k++) { double dx = xi - x[k], dy = yi - y[k], q = 1.0 / (1.0 + dx*dx + dy*dy); z += q; double gx = q*q*dx, gy = q*q*dy; fx += gx; fy += gy; gxs[k] -= gx; gys[k] -= gy; }
      gxs[i] += fx; gys[i] += fy; zs += 2.0 * z; } }
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < n; k++) { double sx = 0, sy = 0; for (int t = 0; t < p; t++) { sx += buf[(size_t)2*n*t + k]; sy += buf[(size_t)2*n*t + n + k]; } F[2*k] = sx / zs; F[2*k+1] = sy / zs; }
  *Z = zs; }
int main(int argc, char **argv) {
  state_t S; if (argc != 2 || read_state(argv[1], &S)) return 1;
  int64_t n = S.n; const double *Y = S.Y0;
  double *x = malloc(n*8), *y = malloc(n*8), *buf = malloc((size_t)2*n*16*8);
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2*i]; y[i] = Y[2*i+1]; }
  double *FC = malloc(2*n*8), *FE = malloc(2*n*8), ZC, ZE, tC, tE;
  printf("exact O(n^2), %s, ms (best of 3)\nthreads | C every point with all | E each pair once | diff F\n", argv[1]);
  for (int q = 0; q < 5; q++) { int p = PS[q]; omp_set_num_threads(p);
    TIME(tC, dC(x, y, n, FC, &ZC)); TIME(tE, dE(x, y, n, FE, &ZE, buf, p));
    printf("  %2d    | %9.1f              | %9.1f        | %.1e\n", p, 1e3*tC, 1e3*tE, rel_max_err(FE, FC, 2*n)); }
  return 0;
}
