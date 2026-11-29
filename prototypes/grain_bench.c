/* grain_bench.c -- πρωτότυπο, ΟΧΙ μέρος του repository. Πάνω στο working tree του 041b7fe
 * (με το TSNE_GRAIN=rule). Τρέχει τις ΙΔΙΕΣ συναρτήσεις του repo (src/openmp ή src/cilk)
 * σε πραγματικό ή συνθετικό γράφημα, και συγκρίνει τιμές του TSNE_GRAIN, εναλλάξ σε γύρους.
 *   ./grain_bench_omp  data/<graph> | -s rand|local <n> <βαθμός>   (OMP_NUM_THREADS)
 *   ./grain_bench_cilk ...                                          (CILK_NWORKERS)
 * Τυπώνει ανά ρύθμιση: φάσεις γραμμών (β + συμμετρικοποίηση + έλξη) και walk, ms,
 * διάμεσος από γύρους x επαναλήψεις. */
#define _POSIX_C_SOURCE 200112L
#include "tsne.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int cmpi(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y) - (x < y); }
static uint64_t rs = 88172645463325252ull;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static csr_t synth(const char *kind, int64_t n, int64_t deg) {
  int64_t m = n * deg / 2; int32_t *a = malloc(m * 4), *b = malloc(m * 4); int64_t e = 0;
  for (int64_t q = 0; q < m; q++) { int64_t i = q % n, j = kind[0] == 'l' ? i + 1 + (int64_t)(rnd() * 200) : (int64_t)(rnd() * n);
    if (j >= n) j -= n; if (j == i) continue; a[e] = (int32_t)i; b[e++] = (int32_t)j; }
  csr_t G = {0}; G.n = n; G.ptr = calloc(n + 1, 8); int64_t *c = calloc(n + 1, 8);
  for (int64_t q = 0; q < e; q++) { c[a[q] + 1]++; c[b[q] + 1]++; }
  for (int64_t i = 0; i < n; i++) c[i + 1] += c[i];
  int32_t *x = malloc(2 * e * 4); int64_t *pos = malloc((n + 1) * 8); memcpy(pos, c, (n + 1) * 8);
  for (int64_t q = 0; q < e; q++) { x[pos[a[q]]++] = b[q]; x[pos[b[q]]++] = a[q]; }
  for (int64_t i = 0; i < n; i++) { qsort(x + c[i], c[i + 1] - c[i], 4, cmpi); int64_t w = 0;
    for (int64_t k = c[i]; k < c[i + 1]; k++) if (k == c[i] || x[k] != x[k - 1]) w++; G.ptr[i + 1] = w; }
  for (int64_t i = 0; i < n; i++) G.ptr[i + 1] += G.ptr[i];
  G.nnz = G.ptr[n]; G.idx = malloc(G.nnz * 4); G.val = malloc(G.nnz * 8);
  for (int64_t i = 0; i < n; i++) { int64_t w = G.ptr[i]; for (int64_t k = c[i]; k < c[i + 1]; k++) if (k == c[i] || x[k] != x[k - 1]) { G.idx[w] = x[k]; G.val[w++] = 1.0; } }
  free(a); free(b); free(c); free(x); free(pos); return G;
}
int main(int argc, char **argv) {
  csr_t G; double *Y; char title[160];
  if (argc >= 5 && !strcmp(argv[1], "-s")) {
    G = synth(argv[2], atoll(argv[3]), atoll(argv[4])); snprintf(title, sizeof title, "synthetic %s n=%s deg~%s", argv[2], argv[3], argv[4]);
    Y = malloc(2 * G.n * 8);
    for (int64_t i = 0; i < G.n; i++) { double cx = 10.0 * (int)(rnd() * 5), cy = 10.0 * (int)(rnd() * 5);   /* 25 ομάδες */
      Y[2 * i] = cx + 3.0 * (rnd() + rnd() - 1.0); Y[2 * i + 1] = cy + 3.0 * (rnd() + rnd() - 1.0); }
  } else {
    graph_t W; state_t S; if (argc < 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
    G = (csr_t){W.n, W.nnz, W.colptr, malloc(W.nnz * 4), W.val}; for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
    free(W.row); Y = S.Y0; snprintf(title, sizeof title, "%s", argv[1]);
  }
  int64_t n = G.n, nnz = G.nnz;
  double *beta = malloc(n * 8), *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8), *Fa = malloc(2 * n * 8), *Fr = malloc(2 * n * 8), Z;
  atree_t T = {0};
  const char *CF[] = {"64", "rule", "16", "256"}; enum { NC = 4, ROUNDS = 3, K = 5 };
  static double tr[NC][ROUNDS * K], tw[NC][ROUNDS * K];
  for (int r = -1; r < ROUNDS; r++)
    for (int c = 0; c < NC; c++) { setenv("TSNE_GRAIN", CF[c], 1);
      for (int k = 0; k < (r < 0 ? 1 : K); k++) {
        double t0 = now();
        compute_conditional(&G, 10.0, beta, cond, unif); symmetrize(&G, cond, unif, P); compute_attraction(&G, P, Y, Fa);
        double t1 = now(); atree_build(&T, Y, n, 16, 16); atree_centers(&T); double t2 = now();
        bh_walk(&T.bh, 0.5, Fr, &Z); double t3 = now();
        if (r >= 0) { tr[c][r * K + k] = t1 - t0; tw[c][r * K + k] = t3 - t2; } } }
  printf("== %s: n %lld, nnz %lld, μέσος βαθμός %.1f\n", title, (long long)n, (long long)nnz, (double)nnz / n);
  for (int c = 0; c < NC; c++) { qsort(tr[c], ROUNDS * K, 8, cmpd); qsort(tw[c], ROUNDS * K, 8, cmpd);
    printf("  TSNE_GRAIN=%-5s γραμμές %8.2f  [%.2f-%.2f]   walk %8.2f  [%.2f-%.2f]\n", CF[c],
           1e3 * tr[c][ROUNDS * K / 2], 1e3 * tr[c][ROUNDS * K / 4], 1e3 * tr[c][3 * ROUNDS * K / 4],
           1e3 * tw[c][ROUNDS * K / 2], 1e3 * tw[c][ROUNDS * K / 4], 1e3 * tw[c][3 * ROUNDS * K / 4]); }
  return 0;
}
