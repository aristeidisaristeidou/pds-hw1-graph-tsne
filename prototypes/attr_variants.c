/* attr_variants.c -- prototype, NOT part of the repository. Built against 5b39d53.
 * Phase 2 (attraction), sequential, caches flushed before each run:
 *   A  the repository: one pass per row, F_i = sum_j a_ij (y_i - y_j), (x,y) pairs
 *   B  two arrays x[], y[] instead of pairs
 *   C  the README's form (D - A) Y^T in two passes: A (nnz) and its row sums,
 *      then D Y^T - A Y^T
 *   R  A on the graph renumbered in Morton order of Y0 (close points get close
 *      numbers); the renumbering itself is timed apart
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -ffast-math -Isrc/common -c -o /tmp/claude-1000/bisect.o src/common/bisect.c
 *   gcc -std=gnu11 -O3 -march=native -Isrc/common -Istarter $(pkg-config --cflags matio) \
 *     -o ../prototypes/attr_variants ../prototypes/attr_variants.c src/seq/pmatrix.c \
 *     src/common/check.c starter/data.c /tmp/claude-1000/bisect.o -lmatio -lm          */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "kernels.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char FL[64 << 20];
static void flush(void) { memset(FL, 1, sizeof FL); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int cmpu(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }

static void attr_A(const csr_t *G, const double *P, const double *Y, double *F) {
  for (int64_t i = 0; i < G->n; i++) attraction_row(G, P, Y, i, F);
}
static void attr_B(const csr_t *G, const double *P, const double *x, const double *y, double *F) {
  for (int64_t i = 0; i < G->n; i++) {
    double xi = x[i], yi = y[i], fx = 0.0, fy = 0.0;
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      double dx = xi - x[j], dy = yi - y[j], a = P[k] / (1.0 + dx * dx + dy * dy);
      fx += a * dx; fy += a * dy;
    }
    F[2 * i] = fx; F[2 * i + 1] = fy;
  }
}
static void attr_C(const csr_t *G, const double *P, const double *Y, double *A, double *Dg, double *F) {
  for (int64_t i = 0; i < G->n; i++) {                 /* pass 1: A and its row sums D */
    double xi = Y[2 * i], yi = Y[2 * i + 1], s = 0.0;
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
      A[k] = P[k] / (1.0 + dx * dx + dy * dy);
      s += A[k];
    }
    Dg[i] = s;
  }
  for (int64_t i = 0; i < G->n; i++) {                 /* pass 2: (D - A) Y^T */
    double ax = 0.0, ay = 0.0;
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      ax += A[k] * Y[2 * j]; ay += A[k] * Y[2 * j + 1];
    }
    F[2 * i] = Dg[i] * Y[2 * i] - ax;
    F[2 * i + 1] = Dg[i] * Y[2 * i + 1] - ay;
  }
}

/* Renumber the graph: new node r is old node perm[r] (Morton order of Y0). */
static void renumber(const csr_t *G, const double *P, const double *Y, uint64_t *key,
                     int64_t *perm, int64_t *inv, csr_t *H, double *PH, double *YH) {
  int64_t n = G->n;
  double x0, y0, side;
  bounding_square(Y, n, &x0, &y0, &side);
  int64_t gmax = (1 << 16) - 1;
  double scale = (double)(gmax + 1) / side;
  for (int64_t i = 0; i < n; i++)         /* 32 bits of key, 21 bits of node number */
    key[i] = (morton_key(Y[2 * i], Y[2 * i + 1], x0, y0, scale, gmax) << 21) | (uint64_t)i;
  qsort(key, (size_t)n, sizeof *key, cmpu);        /* only for this test */
  for (int64_t r = 0; r < n; r++) { perm[r] = (int64_t)(key[r] & ((1u << 21) - 1)); inv[perm[r]] = r; }
  H->ptr[0] = 0;
  for (int64_t r = 0; r < n; r++) {
    int64_t o = perm[r], d = G->ptr[o + 1] - G->ptr[o];
    H->ptr[r + 1] = H->ptr[r] + d;
    for (int64_t k = 0; k < d; k++) {
      H->idx[H->ptr[r] + k] = (int32_t)inv[G->idx[G->ptr[o] + k]];
      PH[H->ptr[r] + k] = P[G->ptr[o] + k];
    }
    YH[2 * r] = Y[2 * o]; YH[2 * r + 1] = Y[2 * o + 1];
  }
}

int main(int argc, char **argv) {
  graph_t W; state_t S; ref_t R;
  if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, malloc(W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  int64_t n = G.n, nnz = G.nnz;
  if (n >= (1 << 21)) { fprintf(stderr, "too many nodes for this test\n"); return 1; }
  double *beta = malloc(n * 8), *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8);
  compute_conditional(&G, S.u, beta, cond, unif);
  symmetrize(&G, cond, unif, P);
  const double *Y = S.Y0;
  double *x = malloc(n * 8), *y = malloc(n * 8);
  for (int64_t i = 0; i < n; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }
  double *FA = malloc(2 * n * 8), *FB = malloc(2 * n * 8), *FC = malloc(2 * n * 8);
  double *FR = malloc(2 * n * 8), *FRo = malloc(2 * n * 8), *Abuf = malloc(nnz * 8), *Dg = malloc(n * 8);
  int64_t *perm = malloc(n * 8), *inv = malloc(n * 8);
  uint64_t *key = malloc(n * 8);
  csr_t H = { n, nnz, malloc((n + 1) * 8), malloc(nnz * 4), NULL };
  double *PH = malloc(nnz * 8), *YH = malloc(2 * n * 8);

  enum { RR = 15 };
  double t[5][RR];
  for (int r = 0; r < RR; r++) {
    double t0;
    flush(); t0 = now(); attr_A(&G, P, Y, FA); t[0][r] = now() - t0;
    flush(); t0 = now(); attr_B(&G, P, x, y, FB); t[1][r] = now() - t0;
    flush(); t0 = now(); attr_C(&G, P, Y, Abuf, Dg, FC); t[2][r] = now() - t0;
    flush(); t0 = now(); renumber(&G, P, Y, key, perm, inv, &H, PH, YH); t[3][r] = now() - t0;
    flush(); t0 = now(); attr_A(&H, PH, YH, FR); t[4][r] = now() - t0;
  }
  for (int64_t r = 0; r < n; r++) { FRo[2 * perm[r]] = FR[2 * r]; FRo[2 * perm[r] + 1] = FR[2 * r + 1]; }
  for (int v = 0; v < 5; v++) qsort(t[v], RR, sizeof(double), cmpd);
  double base = t[0][RR / 2];
  printf("== %s: n = %lld, nnz = %lld; attraction, ms, median of %d (caches flushed)\n",
         argv[1], (long long)n, (long long)nnz, RR);
  printf("  A  repository (one pass, (x,y) pairs)     %7.2f  (%.2f ns per nonzero)   vs ref %.1e\n",
         1e3 * base, 1e9 * base / (double)nnz, rel_max_err(FA, R.Fattr, 2 * n));
  printf("  B  x[] and y[] apart                     %7.2f  (%+.0f%%)   vs A %.1e\n",
         1e3 * t[1][RR / 2], 100 * (t[1][RR / 2] / base - 1), rel_max_err(FB, FA, 2 * n));
  printf("  C  (D - A) Y^T, two passes               %7.2f  (%+.0f%%)   vs A %.1e\n",
         1e3 * t[2][RR / 2], 100 * (t[2][RR / 2] / base - 1), rel_max_err(FC, FA, 2 * n));
  printf("  R  renumbered graph (Morton order of Y0) %7.2f  (%+.0f%%)   vs A %.1e;  renumbering itself %.2f\n",
         1e3 * t[4][RR / 2], 100 * (t[4][RR / 2] / base - 1), rel_max_err(FRo, FA, 2 * n), 1e3 * t[3][RR / 2]);

  /* How far apart in memory the neighbours are: median |i - j| over the nonzeros */
  int64_t *gap = malloc(nnz * 8), *gapH = malloc(nnz * 8);
  for (int64_t i = 0; i < n; i++)
    for (int64_t k = G.ptr[i]; k < G.ptr[i + 1]; k++) { gap[k] = llabs(i - G.idx[k]); gapH[k] = llabs(i - H.idx[k]); }
  qsort(gap, nnz, 8, cmpu); qsort(gapH, nnz, 8, cmpu);
  printf("  median |i - j| over the nonzeros: original %lld, renumbered %lld (Y is %.1f MB)\n",
         (long long)gap[nnz / 2], (long long)gapH[nnz / 2], 16.0 * n / 1e6);
  return 0;
}
