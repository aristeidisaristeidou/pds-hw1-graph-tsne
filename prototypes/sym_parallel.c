/* sym_parallel.c -- prototype: three ways to symmetrize P in parallel (OpenMP),
 * on a weighted graph. NOT part of the repository. From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -ffast-math -Isrc/common -c -o /tmp/bisect.o src/common/bisect.c
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -I../prototypes -Isrc/common -Istarter \
 *       -o ../prototypes/sym_parallel ../prototypes/sym_parallel.c /tmp/bisect.o \
 *       src/common/check.c starter/data.c -lmatio -lm
 *   ../prototypes/sym_parallel data/k49_norm_10NN                                   */
#include "proto_common.h"
#include "kernels.h"
#include "data.h"
static int64_t first_row_at(const csr_t *G, int64_t pos) {      /* first row i with ptr[i] >= pos */
  int64_t lo = 0, hi = G->n; while (lo < hi) { int64_t m = (lo + hi) / 2; if (G->ptr[m] < pos) lo = m + 1; else hi = m; } return lo; }
static int64_t find_entry(const csr_t *G, int64_t j, int64_t i) {
  int64_t lo = G->ptr[j], hi = G->ptr[j + 1] - 1;
  while (lo <= hi) { int64_t m = lo + (hi - lo) / 2; if (G->idx[m] == i) return m; if (G->idx[m] < i) lo = m + 1; else hi = m - 1; } return -1; }
/* A: binary search of (j, i) for every entry, with the uniform-row shortcut */
static void sym_binary(const csr_t *G, const double *cond, const double *unif, double *P) {
  double scale = 1.0 / (2.0 * (double)G->n);
  #pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < G->n; i++)
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k]; double pji = unif[j];
      if (pji == 0.0) pji = cond[find_entry(G, j, i)];
      P[k] = (cond[k] + pji) * scale; }
}
/* B: each pair once (i < j): one binary search, both entries written */
static void sym_pairs(const csr_t *G, const double *cond, const double *unif, double *P) {
  double scale = 1.0 / (2.0 * (double)G->n); (void)unif;
  #pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < G->n; i++)
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k]; if (j < i) continue;
      int64_t kt = find_entry(G, j, i); double v = (cond[k] + cond[kt]) * scale; P[k] = v; P[kt] = v; }
}
/* C: cursors (the sequential method of the repo). Thread t takes a block of
 * rows a_t..a_{t+1}-1 (equal nonzeros) and needs, for every row j, where its
 * cursor starts: the first entry of row j with index >= a_t. Set-up: the
 * owner of row j scans it once and records that for every block. */
static void sym_cursors(const csr_t *G, const double *cond, const double *unif, double *P) {
  double scale = 1.0 / (2.0 * (double)G->n); int64_t n = G->n;
  int p = omp_get_max_threads();
  int64_t *a = malloc((p + 1) * sizeof *a), *start = malloc((size_t)p * n * sizeof *start);
  for (int t = 0; t < p; t++) a[t] = first_row_at(G, G->nnz * t / p);
  a[0] = 0; a[p] = n;
  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    for (int64_t j = a[t]; j < a[t + 1]; j++) {
      if (unif[j] != 0.0) continue;
      int s = 0;
      for (int64_t k = G->ptr[j]; k < G->ptr[j + 1]; k++)
        while (s < p && G->idx[k] >= a[s]) start[(size_t)s++ * n + j] = k;
      while (s < p) start[(size_t)s++ * n + j] = G->ptr[j + 1];
    }
    #pragma omp barrier
    int64_t *cur = start + (size_t)t * n;
    for (int64_t i = a[t]; i < a[t + 1]; i++)
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
        int64_t j = G->idx[k]; double pji = unif[j];
        if (pji == 0.0) pji = cond[cur[j]++];
        P[k] = (cond[k] + pji) * scale; }
  }
  free(a); free(start);
}
int main(int argc, char **argv) {
  graph_t W; state_t S; if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, malloc(W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  int64_t n = G.n; double *beta = malloc(n*8), *unif = malloc(n*8), *cond = malloc(G.nnz*8), *P = malloc(G.nnz*8), *Pseq = malloc(G.nnz*8);
  int64_t *cursor = malloc(n*8); memcpy(cursor, G.ptr, n*8);
  for (int64_t i = 0; i < n; i++) beta[i] = prow_conditional(&G, i, S.u, cond, unif);
  for (int64_t i = 0; i < n; i++) prow_symmetrize(&G, i, cond, unif, cursor, 1.0 / (2.0 * (double)n), Pseq);
  printf("symmetrize, %s, ms (best of 21)\nthreads | A binary search | B each pair once | C cursors | max diff from sequential\n", argv[1]);
  for (int q = 0; q < 5; q++) { omp_set_num_threads(PS[q]); double tA, tB, tC, dA, dB, dC;
    TIME(tA, sym_binary(&G, cond, unif, P));  dA = max_abs_diff(P, Pseq, G.nnz);
    TIME(tB, sym_pairs(&G, cond, unif, P));   dB = max_abs_diff(P, Pseq, G.nnz);
    TIME(tC, sym_cursors(&G, cond, unif, P)); dC = max_abs_diff(P, Pseq, G.nnz);
    printf("  %2d    | %8.3f        | %8.3f         | %8.3f  | %.0e %.0e %.0e\n", PS[q], 1e3*tA, 1e3*tB, 1e3*tC, dA, dB, dC); }
  return 0;
}
