/* sym_search2.c -- prototype, NOT part of the repository. Built against 4a01095.
 * How to find p_{i|j} (the entry (j,i)) when symmetrizing P in parallel:
 *   A  binary search in row j, for every entry            (the repository: "search")
 *   B  branchless binary search (conditional moves)
 *   C  SIMD count: narrow to <= 32 indices, then count those < i, 8 at a time (AVX2)
 *   D  C, each pair once (the longer row searches in the shorter one, writes both)
 *   E  cursors as in the repository 4a01095 (block limits recomputed for every row)
 *   F  cursors, block limits computed once, set-up by one pass over every row
 *   G  F with the set-up done by binary search when the row is long (> 4p)
 *   H  G with compact cursors: only the non-uniform rows have one (slot[j])
 *   A', H'  A and H with non-temporal stores for P (sfence in every thread)
 * Second table: the attraction that follows (it reads P) is added to the time.
 * -w : replace the weights by random symmetric ones (so that
 * the unweighted graphs also have non-uniform rows). Caches as left by the
 * previous call; the order of the methods rotates from repetition to repetition.
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -ffast-math -Isrc/common -c -o /tmp/claude-1000/bisect.o src/common/bisect.c
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -I../prototypes -Isrc/common -Isrc/openmp -Istarter \
 *     $(pkg-config --cflags matio) -o ../prototypes/sym_search2 ../prototypes/sym_search2.c \
 *     src/common/check.c starter/data.c /tmp/claude-1000/bisect.o -lmatio -lm              */
#include "proto_common.h"
#include "kernels.h"
#include "split.h"
#include "data.h"
#include <immintrin.h>

enum { NM = 6, RR = 11 };
static const char *NAME[NM] = {"A binary", "G cursors", "H compact", "A' binary NT", "H' compact NT", "B branchless"};

static inline int64_t find_branchless(const csr_t *G, int64_t j, int64_t i) {
  const int32_t *base = G->idx + G->ptr[j];
  int64_t len = G->ptr[j + 1] - G->ptr[j];
  int32_t v = (int32_t)i;
  while (len > 1) { int64_t h = len / 2; base = base[h - 1] < v ? base + h : base; len -= h; }
  return base - G->idx;
}
static inline int64_t find_simd(const csr_t *G, int64_t j, int64_t i) {
  const int32_t *base = G->idx + G->ptr[j];
  int64_t len = G->ptr[j + 1] - G->ptr[j];
  int32_t v = (int32_t)i;
  while (len > 32) { int64_t h = len / 2; base = base[h - 1] < v ? base + h : base; len -= h; }
  const __m256i vi = _mm256_set1_epi32(v);
  int64_t c = 0, k = 0;
  for (; k + 8 <= len; k += 8)
    c += __builtin_popcount((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(
           _mm256_cmpgt_epi32(vi, _mm256_loadu_si256((const __m256i *)(base + k))))));
  for (; k < len; k++) c += base[k] < v;
  return base + c - G->idx;
}
#define ROWS(FIND) \
  _Pragma("omp parallel for schedule(dynamic, 64)") \
  for (int64_t i = 0; i < G->n; i++) { double pi = unif[i]; \
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) { int64_t j = G->idx[k]; \
      double pij = pi != 0.0 ? pi : cond[k], pji = unif[j]; \
      if (pji == 0.0) pji = cond[FIND(G, j, i)]; \
      P[k] = (pij + pji) * scale; } }
static void mA(const csr_t *G, const double *cond, const double *unif, double scale, double *P) { ROWS(find_in_row) }
static void mB(const csr_t *G, const double *cond, const double *unif, double scale, double *P) { ROWS(find_branchless) }
static void mC(const csr_t *G, const double *cond, const double *unif, double scale, double *P) { ROWS(find_simd) }
static void mD(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < G->n; i++) {
    double pi = unif[i];
    int64_t di = G->ptr[i + 1] - G->ptr[i];
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      if (unif[j] != 0.0) { P[k] = ((pi != 0.0 ? pi : cond[k]) + unif[j]) * scale; continue; }
      if (pi != 0.0) { P[k] = (pi + cond[find_simd(G, j, i)]) * scale; continue; }
      int64_t dj = G->ptr[j + 1] - G->ptr[j];
      if (di > dj || (di == dj && i < j)) {
        int64_t kt = find_simd(G, j, i);
        double v = (cond[k] + cond[kt]) * scale;
        P[k] = v; P[kt] = v;
      }
    }
  }
}
static int64_t *CURS;
static void cursors_run(const csr_t *G, const double *cond, const double *unif, double scale, double *P, int how) {
  int64_t n = G->n; int p = omp_get_max_threads();
  int64_t a[65];
  for (int t = 0; t < p; t++) { int64_t hi; nnz_block(G, t, p, &a[t], &hi); }
  a[p] = n;
  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    for (int64_t j = a[t]; j < a[t + 1]; j++) {
      if (unif[j] != 0.0) continue;
      int64_t ks = G->ptr[j], ke = G->ptr[j + 1];
      if (how == 0) {                                  /* as in the repository */
        int s = 0; int64_t blo, bhi; nnz_block(G, s, p, &blo, &bhi);
        for (int64_t k = ks; k < ke; k++)
          while (s < p && G->idx[k] >= blo) { CURS[(size_t)s * n + j] = k; if (++s < p) nnz_block(G, s, p, &blo, &bhi); }
        while (s < p) CURS[(size_t)s++ * n + j] = ke;
      } else if (how == 2 && ke - ks > 4 * p) {
        int64_t lo = ks;
        for (int s = 0; s < p; s++) {
          int64_t hi = ke;
          while (lo < hi) { int64_t m = lo + (hi - lo) / 2; if (G->idx[m] < a[s]) lo = m + 1; else hi = m; }
          CURS[(size_t)s * n + j] = lo;
        }
      } else {
        int s = 0;
        for (int64_t k = ks; k < ke; k++) while (s < p && G->idx[k] >= a[s]) CURS[(size_t)s++ * n + j] = k;
        while (s < p) CURS[(size_t)s++ * n + j] = ke;
      }
    }
    #pragma omp barrier
    int64_t *cur = CURS + (size_t)t * n;
    for (int64_t i = a[t]; i < a[t + 1]; i++) prow_symmetrize(G, i, cond, unif, cur, scale, P);
  }
}
static void mE(const csr_t *G, const double *c, const double *u, double s, double *P) { cursors_run(G, c, u, s, P, 0); }
static void mF(const csr_t *G, const double *c, const double *u, double s, double *P) { cursors_run(G, c, u, s, P, 1); }
static void mG(const csr_t *G, const double *c, const double *u, double s, double *P) { cursors_run(G, c, u, s, P, 2); }

static inline void put(double *a, double v, int nt) {
  if (nt) { long long b; memcpy(&b, &v, 8); _mm_stream_si64((long long *)a, b); } else *a = v;
}
static int32_t *SLOT;
static inline __attribute__((always_inline)) void compact_run(const csr_t *G, const double *cond, const double *unif, double scale, double *P, int nt) {
  int64_t n = G->n; int p = omp_get_max_threads();
  int64_t a[65], cnt[65];
  for (int t = 0; t < p; t++) { int64_t hi; nnz_block(G, t, p, &a[t], &hi); }
  a[p] = n;
  int64_t m = 0;                                        /* non-uniform rows */
  #pragma omp parallel num_threads(p)
  {
    int t = omp_get_thread_num();
    int64_t c = 0;
    for (int64_t j = a[t]; j < a[t + 1]; j++) c += unif[j] == 0.0;
    cnt[t] = c;
    #pragma omp barrier
    #pragma omp single
    { for (int s = 0; s < p; s++) { int64_t v = cnt[s]; cnt[s] = m; m += v; } }
    int64_t sl = cnt[t];
    for (int64_t j = a[t]; j < a[t + 1]; j++) {
      if (unif[j] != 0.0) continue;
      int64_t ks = G->ptr[j], ke = G->ptr[j + 1];
      SLOT[j] = (int32_t)sl;
      if (ke - ks > 4 * p) {
        int64_t lo = ks;
        for (int s = 0; s < p; s++) {
          int64_t hi = ke;
          while (lo < hi) { int64_t q = lo + (hi - lo) / 2; if (G->idx[q] < a[s]) lo = q + 1; else hi = q; }
          CURS[(size_t)s * m + sl] = lo;
        }
      } else {
        int s = 0;
        for (int64_t k = ks; k < ke; k++) while (s < p && G->idx[k] >= a[s]) CURS[(size_t)s++ * m + sl] = k;
        while (s < p) CURS[(size_t)s++ * m + sl] = ke;
      }
      sl++;
    }
    #pragma omp barrier
    int64_t *cur = CURS + (size_t)t * m;
    for (int64_t i = a[t]; i < a[t + 1]; i++) {
      double pi = unif[i];
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
        int64_t j = G->idx[k];
        double pij = pi != 0.0 ? pi : cond[k], pji = unif[j];
        if (pji == 0.0) pji = cond[cur[SLOT[j]]++];
        put(&P[k], (pij + pji) * scale, nt);
      }
    }
    if (nt) _mm_sfence();
  }
}
static void mH(const csr_t *G, const double *c, const double *u, double s, double *P) { compact_run(G, c, u, s, P, 0); }
static void mHn(const csr_t *G, const double *c, const double *u, double s, double *P) { compact_run(G, c, u, s, P, 1); }
static void mAn(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  #pragma omp parallel
  {
    #pragma omp for schedule(dynamic, 64) nowait
    for (int64_t i = 0; i < G->n; i++) { double pi = unif[i];
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) { int64_t j = G->idx[k];
        double pij = pi != 0.0 ? pi : cond[k], pji = unif[j];
        if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
        put(&P[k], (pij + pji) * scale, 1); } }
    _mm_sfence();
  }
}
typedef void (*fn)(const csr_t *, const double *, const double *, double, double *);
static const fn F[NM] = {mA, mG, mH, mAn, mHn, mB};
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pair_weight(int64_t i, int64_t j) {
  uint64_t a = (uint64_t)(i < j ? i : j), b = (uint64_t)(i < j ? j : i), h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  h ^= h >> 31; h *= 0x94D049BB133111EBull; h ^= h >> 29;
  return 0.1 + 0.9 * (double)(h >> 11) / 9007199254740992.0;
}
int main(int argc, char **argv) {
  graph_t W; state_t S;
  if (argc < 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  int synth = argc > 2 && !strcmp(argv[2], "-w");
  csr_t G = { W.n, W.nnz, W.colptr, malloc(W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row);
  int64_t n = G.n, nnz = G.nnz, nonu = 0, need = 0;
  if (synth) {
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < n; i++) for (int64_t k = G.ptr[i]; k < G.ptr[i + 1]; k++) G.val[k] = pair_weight(i, G.idx[k]);
  }
  double *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8), *Pref = malloc(nnz * 8);
  SLOT = malloc(n * 4); memset(SLOT, 0, n * 4);
  double *FA = malloc(2 * n * 8); memset(FA, 0, 2 * n * 8);
  CURS = malloc((size_t)16 * n * 8); memset(CURS, 0, (size_t)16 * n * 8); memset(P, 0, nnz * 8);
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < n; i++) (void)prow_conditional(&G, i, S.u, cond, unif);
  for (int64_t i = 0; i < n; i++) nonu += unif[i] == 0.0;
  for (int64_t k = 0; k < nnz; k++) need += unif[G.idx[k]] == 0.0;
  double scale = 1.0 / (2.0 * (double)n), tseq[RR];
  int64_t *cursor = malloc(n * 8);
  for (int r = 0; r < RR; r++) {                       /* the sequential version */
    double t0 = now(); memcpy(cursor, G.ptr, n * 8);
    for (int64_t i = 0; i < n; i++) prow_symmetrize(&G, i, cond, unif, cursor, scale, Pref);
    tseq[r] = now() - t0;
  }
  qsort(tseq, RR, 8, cmpd);
  printf("== %s%s: n %lld, nnz %lld; non-uniform rows %.0f%%, entries that need (j,i) %.0f%%; seq (cursors) %.2f ms; median of %d\n",
         argv[1], synth ? " + random weights" : "", (long long)n, (long long)nnz, 100.0 * nonu / n, 100.0 * need / nnz, 1e3 * tseq[RR / 2], RR);
  printf("%-16s %9s %9s %9s %9s %9s   same P\n", "ms", "p=1", "p=2", "p=4", "p=8", "p=16");
  static double med[NM][5], med2[NM][5]; int ok[NM]; for (int v = 0; v < NM; v++) ok[v] = 1;
  for (int q = 0; q < 5; q++) {
    omp_set_num_threads(PS[q]);
    static double t[NM][RR], t2[NM][RR];
    for (int r = -1; r < RR; r++)
      for (int w = 0; w < NM; w++) {
        int v = (w + r + NM) % NM;
        double t0 = now(); F[v](&G, cond, unif, scale, P); double dt = now() - t0;
        _Pragma("omp parallel for schedule(dynamic, 64)")
        for (int64_t i = 0; i < n; i++) attraction_row(&G, P, S.Y0, i, FA);
        double dt2 = now() - t0;
        if (r >= 0) { t[v][r] = dt; t2[v][r] = dt2; }
        if (r == 0 && memcmp(P, Pref, nnz * 8)) ok[v] = 0;
        if (r == 0) memset(P, 0, nnz * 8);
      }
    for (int v = 0; v < NM; v++) { qsort(t[v], RR, 8, cmpd); med[v][q] = 1e3 * t[v][RR / 2]; qsort(t2[v], RR, 8, cmpd); med2[v][q] = 1e3 * t2[v][RR / 2]; }
  }
  for (int v = 0; v < NM; v++) { printf("%-16s", NAME[v]); for (int q = 0; q < 5; q++) printf(" %9.2f", med[v][q]); printf("  | + attraction"); for (int q = 0; q < 5; q++) printf(" %7.2f", med2[v][q]); printf("   %s\n", ok[v] ? "yes" : "NO"); }
  return 0;
}
