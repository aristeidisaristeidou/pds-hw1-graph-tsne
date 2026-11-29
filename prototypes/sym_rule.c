/* sym_rule.c -- πρωτότυπο, ΟΧΙ μέρος του repository. Πάνω στο da10596.
 * Ερώτημα: από πόσα threads και πάνω η δυαδική αναζήτηση κερδίζει τους μετρητές
 * στη συμμετρικοποίηση, και είναι αυτό το όριο ίδιο για όλα τα γραφήματα;
 *   A  δυαδική αναζήτηση, dynamic,64
 *   G  μετρητές ανά thread (n ανά thread), όρια μπλοκ υπολογισμένα μία φορά
 *   H  μετρητές μόνο για τις μη ομοιόμορφες γραμμές (συμπαγείς)
 *   R  επιλογή ΑΝΑ ΓΡΑΜΜΗ (ιδέα του PoTra): μετρητής μόνο για τις γραμμές με βαθμό
 *      >= 2p, δυαδική αναζήτηση για τις υπόλοιπες (2026-11-26)
 * Για τους G τυπώνει και πού πάει ο χρόνος: προετοιμασία, και ο πιο αργός /
 * μέσος χρόνος ανά thread στο κυρίως πέρασμα (ανισορροπία).
 * Γραφήματα: <αρχείο> [-w]  ή  -s <είδος> <n> <βαθμός>
 *   είδος: rand (τυχαίοι γείτονες), local (γείτονες σε απόσταση <= 200),
 *          hub (άνισοι βαθμοί: το άκρο κάθε ακμής επιλέγεται με κλίση στα μικρά i)
 * Μεταγλώττιση όπως το sym_search.c, με τις κεφαλίδες του da10596 (git show da10596:...). */
#include "proto_common.h"
#include "kernels.h"
#include "split.h"
#include "data.h"
#include <math.h>
enum { NM = 4, RR = 9, NP = 7 };
static const int PP[NP] = {1, 2, 4, 6, 8, 12, 16};
static const char *NAME[NM] = {"A binary", "G cursors", "H compact", "R per-row"};
static int64_t *CURS; static int32_t *SLOT;
static double tset[16], trun[16];
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int cmpi(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y) - (x < y); }
static double pair_weight(int64_t i, int64_t j) {
  uint64_t a = (uint64_t)(i < j ? i : j), b = (uint64_t)(i < j ? j : i), h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
  h ^= h >> 31; h *= 0x94D049BB133111EBull; h ^= h >> 29;
  return 0.1 + 0.9 * (double)(h >> 11) / 9007199254740992.0;
}
static uint64_t rs = 88172645463325252ull;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static csr_t synth(const char *kind, int64_t n, int64_t deg) {   /* deg/2 ακμές ανά κόμβο, συμμετρικά */
  int64_t m = n * deg / 2; int32_t *a = malloc(m * 4), *b = malloc(m * 4); int64_t e = 0;
  for (int64_t q = 0; q < m; q++) {
    int64_t i = q % n, j;
    if (kind[0] == 'l') j = i + 1 + (int64_t)(rnd() * 200); else if (kind[0] == 'h') { double r = rnd(); j = (int64_t)(r * r * r * n); } else j = (int64_t)(rnd() * n);
    if (j >= n) j -= n; 
    if (j == i) continue;
    a[e] = (int32_t)i; b[e++] = (int32_t)j;
  }
  csr_t G = {0}; G.n = n; G.ptr = calloc(n + 2, 8); int64_t *c = calloc(n + 2, 8);
  for (int64_t q = 0; q < e; q++) { c[a[q] + 1]++; c[b[q] + 1]++; }
  for (int64_t i = 0; i < n; i++) c[i + 1] += c[i];
  int32_t *x = malloc(2 * e * 4); int64_t *pos = malloc((n + 1) * 8); memcpy(pos, c, (n + 1) * 8);
  for (int64_t q = 0; q < e; q++) { x[pos[a[q]]++] = b[q]; x[pos[b[q]]++] = a[q]; }
  #pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n; i++) { qsort(x + c[i], c[i + 1] - c[i], 4, cmpi);
    int64_t w = 0; for (int64_t k = c[i]; k < c[i + 1]; k++) if (k == c[i] || x[k] != x[k - 1]) w++; G.ptr[i + 1] = w; }
  for (int64_t i = 0; i < n; i++) G.ptr[i + 1] += G.ptr[i];
  G.nnz = G.ptr[n]; G.idx = malloc(G.nnz * 4); G.val = malloc(G.nnz * 8);
  #pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < n; i++) { int64_t w = G.ptr[i]; for (int64_t k = c[i]; k < c[i + 1]; k++) if (k == c[i] || x[k] != x[k - 1]) G.idx[w++] = x[k]; }
  free(a); free(b); free(c); free(x); free(pos);
  return G;
}
static void mA(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < G->n; i++) prow_symmetrize_search(G, i, cond, unif, scale, P);
}
static void setrow(const csr_t *G, int64_t j, int p, const int64_t *a, int64_t stride, int64_t at) {
  int64_t ks = G->ptr[j], ke = G->ptr[j + 1];
  if (ke - ks > 4 * p) { int64_t lo = ks;
    for (int s = 0; s < p; s++) { int64_t hi = ke; while (lo < hi) { int64_t q = lo + (hi - lo) / 2; if (G->idx[q] < a[s]) lo = q + 1; else hi = q; } CURS[(size_t)s * stride + at] = lo; }
  } else { int s = 0;
    for (int64_t k = ks; k < ke; k++) while (s < p && G->idx[k] >= a[s]) CURS[(size_t)s++ * stride + at] = k;
    while (s < p) CURS[(size_t)s++ * stride + at] = ke; }
}
static void mG(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  int64_t n = G->n, a[65]; int p = omp_get_max_threads();
  for (int t = 0; t < p; t++) { int64_t hi; nnz_block(G, t, p, &a[t], &hi); } a[p] = n;
  #pragma omp parallel num_threads(p)
  { int t = omp_get_thread_num(); double t0 = now();
    for (int64_t j = a[t]; j < a[t + 1]; j++) if (unif[j] == 0.0) setrow(G, j, p, a, n, j);
    tset[t] = now() - t0;
    #pragma omp barrier
    t0 = now(); int64_t *cur = CURS + (size_t)t * n;
    for (int64_t i = a[t]; i < a[t + 1]; i++) prow_symmetrize(G, i, cond, unif, cur, scale, P);
    trun[t] = now() - t0; }
}
static void mH(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  int64_t n = G->n, a[65], cnt[65], m = 0; int p = omp_get_max_threads();
  for (int t = 0; t < p; t++) { int64_t hi; nnz_block(G, t, p, &a[t], &hi); } a[p] = n;
  #pragma omp parallel num_threads(p)
  { int t = omp_get_thread_num(); int64_t c = 0;
    for (int64_t j = a[t]; j < a[t + 1]; j++) c += unif[j] == 0.0;
    cnt[t] = c;
    #pragma omp barrier
    #pragma omp single
    { for (int s = 0; s < p; s++) { int64_t v = cnt[s]; cnt[s] = m; m += v; } }
    int64_t sl = cnt[t];
    for (int64_t j = a[t]; j < a[t + 1]; j++) if (unif[j] == 0.0) { SLOT[j] = (int32_t)sl; setrow(G, j, p, a, m, sl++); }
    #pragma omp barrier
    int64_t *cur = CURS + (size_t)t * m;
    for (int64_t i = a[t]; i < a[t + 1]; i++) { double pi = unif[i];
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) { int64_t j = G->idx[k]; double pij = pi != 0.0 ? pi : cond[k], pji = unif[j];
        if (pji == 0.0) pji = cond[cur[SLOT[j]]++]; P[k] = (pij + pji) * scale; } } }
}

static void mR(const csr_t *G, const double *cond, const double *unif, double scale, double *P) {
  int64_t n = G->n, a[65], cnt[65], m = 0; int p = omp_get_max_threads();
  for (int t = 0; t < p; t++) { int64_t hi; nnz_block(G, t, p, &a[t], &hi); } a[p] = n;
  #pragma omp parallel num_threads(p)
  { int t = omp_get_thread_num(); int64_t c = 0;
    for (int64_t j = a[t]; j < a[t + 1]; j++) c += unif[j] == 0.0 && G->ptr[j + 1] - G->ptr[j] >= 2 * p;
    cnt[t] = c;
    #pragma omp barrier
    #pragma omp single
    { for (int s = 0; s < p; s++) { int64_t v = cnt[s]; cnt[s] = m; m += v; } }
    int64_t sl = cnt[t];
    for (int64_t j = a[t]; j < a[t + 1]; j++) if (unif[j] == 0.0) {
      if (G->ptr[j + 1] - G->ptr[j] >= 2 * p) { SLOT[j] = (int32_t)sl; setrow(G, j, p, a, m, sl++); }
      else SLOT[j] = -1; }
    #pragma omp barrier
    int64_t *cur = CURS + (size_t)t * m;
    for (int64_t i = a[t]; i < a[t + 1]; i++) { double pi = unif[i];
      for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) { int64_t j = G->idx[k]; double pij = pi != 0.0 ? pi : cond[k], pji = unif[j];
        if (pji == 0.0) { int32_t sj = SLOT[j]; pji = cond[sj >= 0 ? cur[sj]++ : find_in_row(G, j, i)]; }
        P[k] = (pij + pji) * scale; } } }
}
typedef void (*fn)(const csr_t *, const double *, const double *, double, double *);
static const fn F[NM] = {mA, mG, mH, mR};
int main(int argc, char **argv) {
  csr_t G; char title[200];
  if (argc >= 5 && !strcmp(argv[1], "-s")) { G = synth(argv[2], atoll(argv[3]), atoll(argv[4])); snprintf(title, 200, "synthetic %s n=%s deg~%s", argv[2], argv[3], argv[4]); }
  else { graph_t W; if (argc < 2 || read_graph(argv[1], &W)) return 1;
    G = (csr_t){W.n, W.nnz, W.colptr, malloc(W.nnz * 4), W.val}; for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k]; free(W.row); snprintf(title, 200, "%s%s", argv[1], argc > 2 ? " + random weights" : ""); }
  if (argc > 2)
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < G.n; i++) for (int64_t k = G.ptr[i]; k < G.ptr[i + 1]; k++) G.val[k] = pair_weight(i, G.idx[k]);
  int64_t n = G.n, nnz = G.nnz, m = 0, need = 0;
  double *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8), *Pref = malloc(nnz * 8), scale = 1.0 / (2.0 * n);
  SLOT = malloc(n * 4); CURS = malloc((size_t)16 * n * 8); memset(CURS, 0, (size_t)16 * n * 8); memset(P, 0, nnz * 8); memset(SLOT, 0, n * 4);
  #pragma omp parallel for schedule(dynamic, 64)
  for (int64_t i = 0; i < n; i++) (void)prow_conditional(&G, i, 10.0, cond, unif);
  for (int64_t i = 0; i < n; i++) m += unif[i] == 0.0;
  for (int64_t k = 0; k < nnz; k++) need += unif[G.idx[k]] == 0.0;
  int64_t *cursor = malloc(n * 8); memcpy(cursor, G.ptr, n * 8);
  for (int64_t i = 0; i < n; i++) prow_symmetrize(&G, i, cond, unif, cursor, scale, Pref);
  printf("== %s: n %lld, nnz %lld; non-uniform rows %.0f%%, their mean degree %.1f\n", title, (long long)n, (long long)nnz, 100.0 * m / n, (double)need / m);
  static double t[NM][RR], med[NM][NP], st[NP], im[NP]; int ok = 1;
  for (int q = 0; q < NP; q++) { int p = PP[q]; omp_set_num_threads(p); double s1[RR], s2[RR];
    for (int r = -1; r < RR; r++) for (int w = 0; w < NM; w++) { int v = (w + r + NM) % NM; double t0 = now(); F[v](&G, cond, unif, scale, P); double dt = now() - t0;
        if (r >= 0) { t[v][r] = dt; if (v == 1) { double mx = 0, sum = 0, ms = 0; for (int x = 0; x < p; x++) { if (trun[x] > mx) mx = trun[x]; sum += trun[x]; if (tset[x] > ms) ms = tset[x]; } s1[r] = ms; s2[r] = mx / (sum / p); } }
        if (r == 0) { if (memcmp(P, Pref, nnz * 8)) ok = 0; memset(P, 0, nnz * 8); } }
    for (int v = 0; v < NM; v++) { qsort(t[v], RR, 8, cmpd); med[v][q] = 1e3 * t[v][RR / 2]; }
    qsort(s1, RR, 8, cmpd); qsort(s2, RR, 8, cmpd); st[q] = 1e3 * s1[RR / 2]; im[q] = s2[RR / 2]; }
  printf("%-14s", "ms  p ="); for (int q = 0; q < NP; q++) printf(" %8d", PP[q]); printf("\n");
  for (int v = 0; v < NM; v++) { printf("%-14s", NAME[v]); for (int q = 0; q < NP; q++) printf(" %8.2f", med[v][q]); printf("\n"); }
  printf("%-14s", "G: set-up"); for (int q = 0; q < NP; q++) printf(" %8.2f", st[q]); printf("\n%-14s", "G: max/mean"); for (int q = 0; q < NP; q++) printf(" %8.2f", im[q]);
  printf("\n%-14s", "winner"); for (int q = 0; q < NP; q++) { double x = med[0][q], y = med[1][q]; printf(" %8s", fabs(x - y) < 0.1 * fmin(x, y) ? "tie" : x < y ? "binary" : "cursors"); } printf("   P %s\n\n", ok ? "ok" : "WRONG"); fflush(stdout);
  return 0;
}
