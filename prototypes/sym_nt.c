/* sym_nt.c -- prototype, NOT part of the repository. Built against the
 * working tree of 2026-11-24 (after 4042967, OpenMP version uncommitted).
 * Symmetrize with ordinary stores vs non-temporal stores (movnti: the line
 * is not read from memory before it is written, and not kept in the cache),
 * and the attraction right after it (it reads P), OpenMP dynamic,64.
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -ffast-math -Isrc/common -c -o /tmp/claude-1000/bisect.o src/common/bisect.c
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -I../prototypes -Isrc/common -Istarter \
 *     -o ../prototypes/sym_nt ../prototypes/sym_nt.c src/common/check.c starter/data.c \
 *     /tmp/claude-1000/bisect.o -lmatio -lm                                              */
#include "proto_common.h"
#include "kernels.h"
#include "data.h"
#include <immintrin.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static inline void sym_row_nt(const csr_t *G, int64_t i, const double *cond, const double *unif, double scale, double *P) {
  double pi = unif[i];
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    double v = (pij + pji) * scale;
    long long bits; memcpy(&bits, &v, 8);
    _mm_stream_si64((long long *)&P[k], bits);
  }
}
int main(int argc, char **argv) {
  graph_t W; state_t S;
  if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, malloc(W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  int64_t n = G.n, nnz = G.nnz;
  double *beta = malloc(n * 8), *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8), *P2 = malloc(nnz * 8), *F = malloc(2 * n * 8);
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < n; i++) beta[i] = prow_conditional(&G, i, S.u, cond, unif);
  memset(P, 0, nnz * 8); memset(P2, 0, nnz * 8);
  double scale = 1.0 / (2.0 * (double)n);
  printf("%s, nnz = %lld, P = %.0f MB; ms, median of 11 (sym, then attraction reading that P)\n", argv[1], (long long)nnz, nnz * 8 / 1e6);
  printf("threads | sym normal | attr after | sym NT | attr after | same P\n");
  for (int q = 0; q < 5; q++) {
    omp_set_num_threads(PS[q]);
    double t[4][11];
    for (int r = 0; r < 11; r++) {
      double t0 = now();
      #pragma omp parallel for schedule(dynamic, 64)
      for (int64_t i = 0; i < n; i++) prow_symmetrize_search(&G, i, cond, unif, scale, P);
      t[0][r] = now() - t0; t0 = now();
      #pragma omp parallel for schedule(dynamic, 64)
      for (int64_t i = 0; i < n; i++) attraction_row(&G, P, S.Y0, i, F);
      t[1][r] = now() - t0; t0 = now();
      #pragma omp parallel for schedule(dynamic, 64)
      for (int64_t i = 0; i < n; i++) sym_row_nt(&G, i, cond, unif, scale, P2);
      _mm_sfence();
      t[2][r] = now() - t0; t0 = now();
      #pragma omp parallel for schedule(dynamic, 64)
      for (int64_t i = 0; i < n; i++) attraction_row(&G, P2, S.Y0, i, F);
      t[3][r] = now() - t0;
    }
    for (int v = 0; v < 4; v++) qsort(t[v], 11, 8, cmpd);
    printf("  %2d    | %8.2f   | %8.2f   | %6.2f | %8.2f   | %s\n", PS[q], 1e3 * t[0][5], 1e3 * t[1][5], 1e3 * t[2][5], 1e3 * t[3][5], memcmp(P, P2, nnz * 8) ? "NO" : "yes");
  }
  return 0;
}
