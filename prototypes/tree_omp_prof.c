/* tree_omp_prof.c -- πρωτότυπο, ΟΧΙ μέρος του repository. Πάνω στο 3cd9210.
 * Γιατί η κατασκευή του adaptive δέντρου στο OpenMP γίνεται πιο αργή στα 16 threads;
 * Αντίγραφο του src/openmp/tree_adaptive.c με χρονόμετρα ανά κομμάτι και τρεις αλλαγές:
 *   dyn   : βρόχοι των επιπέδων και των κέντρων με schedule(dynamic, 16) αντί για static
 *   blk=k : radix sort με k x threads μπλοκ (ιστόγραμμα ανά μπλοκ, dynamic) αντί για 1 ανά thread
 *   one   : ένα παράλληλο τμήμα για όλα τα περάσματα του radix (όπως τώρα) -- πάντα
 * Χρονόμετρα: τετράγωνο, κλειδιά, radix, αντιγραφή σημείων, επίπεδα, κέντρα.
 *   ./tree_omp_prof data/<graph> [factor]   (factor > 1: τα σημεία επαναλαμβάνονται με θόρυβο)
 * Από το graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -I../prototypes -Isrc/common -Istarter $(pkg-config --cflags matio) \
 *     -o ../prototypes/tree_omp_prof ../prototypes/tree_omp_prof.c src/common/check.c starter/data.c -lmatio -lm */
#include "proto_common.h"
#include "bh.h"
#include "data.h"
#define RADIX_BITS 11
#define RADIX (1 << RADIX_BITS)
#define PAR_MIN 256
enum { S_BOX, S_KEYS, S_RADIX, S_GATHER, S_LEVELS, S_CENTERS, NS };
static const char *SN[NS] = {"τετράγ.", "κλειδιά", "radix", "αντιγρ.", "επίπεδα", "κέντρα"};
static double ts[NS];
static int DYN, BLK;
static void *xmalloc(size_t b) { void *p = aligned_alloc(64, (b + 63) / 64 * 64); if (!p) exit(1); return p; }
static void box(const double *Y, int64_t n, double *x0, double *y0, double *side) {
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  #pragma omp parallel for schedule(static) reduction(min:xmin, ymin) reduction(max:xmax, ymax)
  for (int64_t i = 0; i < n; i++) { double x = Y[2*i], y = Y[2*i+1]; if (x < xmin) xmin = x; if (x > xmax) xmax = x; if (y < ymin) ymin = y; if (y > ymax) ymax = y; }
  double s = fmax(xmax - xmin, ymax - ymin); *x0 = xmin; *y0 = ymin; *side = s > 0 ? s : 1;
}
static int64_t *H; static int Hcap;
static int radix(atree_t *T, int64_t n, int keybits) {
  int passes = (keybits + RADIX_BITS - 1) / RADIX_BITS, p = omp_get_max_threads(), nb = BLK * p;
  if (Hcap < nb) { free(H); H = xmalloc((size_t)nb * RADIX * 8); Hcap = nb; }
  #pragma omp parallel
  {
    for (int pass = 0; pass < passes; pass++) {
      int shift = pass * RADIX_BITS, src = pass & 1;
      const uint64_t *k = T->kbuf[src]; const int32_t *id = T->ibuf[src];
      uint64_t *k2 = T->kbuf[1 - src]; int32_t *id2 = T->ibuf[1 - src];
      #pragma omp for schedule(dynamic, 1)
      for (int b = 0; b < nb; b++) { int64_t *h = H + (size_t)b * RADIX; memset(h, 0, RADIX * 8);
        for (int64_t i = n * b / nb; i < n * (b + 1) / nb; i++) h[(k[i] >> shift) & (RADIX - 1)]++; }
      #pragma omp single
      { int64_t sum = 0; for (int d = 0; d < RADIX; d++) for (int b = 0; b < nb; b++) { int64_t *c = &H[(size_t)b * RADIX + d]; int64_t v = *c; *c = sum; sum += v; } }
      #pragma omp for schedule(dynamic, 1)
      for (int b = 0; b < nb; b++) { int64_t *h = H + (size_t)b * RADIX;
        for (int64_t i = n * b / nb; i < n * (b + 1) / nb; i++) { int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++; k2[q] = k[i]; id2[q] = id[i]; } }
    }
  }
  return passes & 1;
}
static int32_t fwd(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) { int32_t mid = lo + (hi - lo) / 2; if (((key[mid] >> shift) & 3) < q) lo = mid + 1; else hi = mid; } return lo; }
static void fill(atree_t *T, int64_t at, int32_t lo, int32_t count, int level) {
  bhquad_t *Q = &T->bh.quad[at]; int shift = 2 * (T->D - level); int32_t cut[5]; cut[0] = lo; cut[4] = lo + count;
  for (int q = 1; q < 4; q++) cut[q] = fwd(T->key, cut[q - 1], cut[4], shift, (uint64_t)q);
  Q->level = level; for (int c = 0; c < 4; c++) { Q->start[c] = cut[c]; Q->count[c] = cut[c + 1] - cut[c]; }
}
static void build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
  if (!B->xs) { B->xs = xmalloc((n + 4) * 8); B->ys = xmalloc((n + 4) * 8);
    for (int b = 0; b < 2; b++) { T->kbuf[b] = xmalloc(n * 8); T->ibuf[b] = xmalloc(n * 4); }
    T->capacity = 1024; B->quad = xmalloc(T->capacity * sizeof(bhquad_t)); }
  B->n = n; B->levels = D; B->root_leaf = n <= m; T->m = m; T->D = D;
  double t = now(); box(Y, n, &B->x0, &B->y0, &B->side); ts[S_BOX] += now() - t; t = now();
  int64_t gmax = ((int64_t)1 << D) - 1; double scale = (gmax + 1) / B->side;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) { T->kbuf[0][i] = morton_key(Y[2*i], Y[2*i+1], B->x0, B->y0, scale, gmax); T->ibuf[0][i] = (int32_t)i; }
  ts[S_KEYS] += now() - t; t = now();
  int w = radix(T, n, 2 * D); T->key = T->kbuf[w]; B->perm = T->ibuf[w];
  ts[S_RADIX] += now() - t; t = now();
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) { int64_t i = B->perm[q]; B->xs[q] = Y[2*i]; B->ys[q] = Y[2*i+1]; }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0;
  ts[S_GATHER] += now() - t; t = now();
  B->nquad = 0; T->nlev = 0;
  fill(T, 0, 0, (int32_t)n, 1); int64_t lo = 0, hi = 1; T->lev[0] = 0;
  while (lo < hi) {
    int64_t len = hi - lo;
    if (len > T->split_cap) { free(T->split); T->split_cap = 2 * len; T->split = xmalloc(T->split_cap * 4); }
    if (DYN) {
      #pragma omp parallel for schedule(dynamic, 16) if (len >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { const bhquad_t *Q = &B->quad[k]; int s = 0; for (int c = 0; c < 4; c++) s += Q->count[c] > m && Q->level < D; T->split[k - lo] = s; }
    } else {
      #pragma omp parallel for schedule(static) if (len >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { const bhquad_t *Q = &B->quad[k]; int s = 0; for (int c = 0; c < 4; c++) s += Q->count[c] > m && Q->level < D; T->split[k - lo] = s; }
    }
    int64_t total = 0; for (int64_t k = 0; k < len; k++) { int32_t v = T->split[k]; T->split[k] = (int32_t)total; total += v; }
    if (hi + total > T->capacity) { while (hi + total > T->capacity) T->capacity *= 2; bhquad_t *q = xmalloc(T->capacity * sizeof *q); memcpy(q, B->quad, hi * sizeof *q); free(B->quad); B->quad = q; }
    if (DYN) {
      #pragma omp parallel for schedule(dynamic, 16) if (len >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { bhquad_t *Q = &B->quad[k]; int64_t j = hi + T->split[k - lo];
        for (int c = 0; c < 4; c++) { if (Q->count[c] > m && Q->level < D) { Q->next[c] = (int32_t)j; fill(T, j, Q->start[c], Q->count[c], Q->level + 1); j++; } else Q->next[c] = -1; } }
    } else {
      #pragma omp parallel for schedule(static) if (len >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { bhquad_t *Q = &B->quad[k]; int64_t j = hi + T->split[k - lo];
        for (int c = 0; c < 4; c++) { if (Q->count[c] > m && Q->level < D) { Q->next[c] = (int32_t)j; fill(T, j, Q->start[c], Q->count[c], Q->level + 1); j++; } else Q->next[c] = -1; } }
    }
    lo = hi; hi += total; T->lev[++T->nlev] = lo;
  }
  B->nquad = hi;
  ts[S_LEVELS] += now() - t;
}
static void centers(atree_t *T) {
  double t = now(); bhtree_t *B = &T->bh;
  for (int l = T->nlev - 1; l >= 0; l--) { int64_t lo = T->lev[l], hi = T->lev[l + 1];
    if (DYN) {
      #pragma omp parallel for schedule(dynamic, 16) if (hi - lo >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { bhquad_t *Q = &B->quad[k]; for (int c = 0; c < 4; c++) { if (Q->next[c] < 0) center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]); else { int32_t x; merge_children(&B->quad[Q->next[c]], &x, &Q->cx[c], &Q->cy[c]); } } }
    } else {
      #pragma omp parallel for schedule(static) if (hi - lo >= PAR_MIN)
      for (int64_t k = lo; k < hi; k++) { bhquad_t *Q = &B->quad[k]; for (int c = 0; c < 4; c++) { if (Q->next[c] < 0) center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]); else { int32_t x; merge_children(&B->quad[Q->next[c]], &x, &Q->cx[c], &Q->cy[c]); } } }
    } }
  ts[S_CENTERS] += now() - t;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
int main(int argc, char **argv) {
  state_t S; if (argc < 2 || read_state(argv[1], &S)) return 1;
  int f = argc > 2 ? atoi(argv[2]) : 1; int64_t n = S.n * f;
  double *Y = malloc(2 * n * 8);
  uint64_t r = 12345;
  for (int64_t i = 0; i < n; i++) { int64_t o = i % S.n; r ^= r << 13; r ^= r >> 7; r ^= r << 17;
    double e = f > 1 ? 1e-3 * ((double)(r >> 11) / 9007199254740992.0 - 0.5) : 0; Y[2*i] = S.Y0[2*o] + e; Y[2*i+1] = S.Y0[2*o+1] - e; }
  struct { const char *name; int dyn, blk; } V[] = {{"σήμερα", 0, 1}, {"dyn", 1, 1}, {"blk=4", 0, 4}, {"dyn+blk=4", 1, 4}};
  enum { NV = 4, RR = 25, ROUNDS = 3 };
  static atree_t T[NV];
  printf("== %s x%d: n = %lld; ms, διάμεσος %d κατασκευών x %d γύροι (εναλλάξ)\n", argv[1], f, (long long)n, RR, ROUNDS);
  const int PSET[] = {8, 16};
  for (int qi = 0; qi < 2; qi++) { int p = PSET[qi]; omp_set_num_threads(p);
    static double st[NV][ROUNDS * RR][NS + 1];
    for (int v = 0; v < NV; v++) { DYN = V[v].dyn; BLK = V[v].blk; build(&T[v], Y, n, 16, 16); centers(&T[v]); }
    for (int round = 0; round < ROUNDS; round++)
      for (int v = 0; v < NV; v++) { DYN = V[v].dyn; BLK = V[v].blk;
        for (int k = 0; k < RR; k++) { memset(ts, 0, sizeof ts); double t0 = now(); build(&T[v], Y, n, 16, 16); centers(&T[v]);
          double *x = st[v][round * RR + k]; for (int s = 0; s < NS; s++) x[s] = ts[s]; x[NS] = now() - t0; } }
    printf("  p=%2d %-10s", p, ""); for (int s = 0; s < NS; s++) printf(" %8s", SN[s]); printf("   σύνολο  [διασπορά: 25%%-75%%]\n");
    for (int v = 0; v < NV; v++) { printf("       %-10s", V[v].name);
      for (int s = 0; s <= NS; s++) { double a[ROUNDS * RR]; for (int k = 0; k < ROUNDS * RR; k++) a[k] = st[v][k][s]; qsort(a, ROUNDS * RR, 8, cmpd);
        printf(" %8.3f", 1e3 * a[ROUNDS * RR / 2]); if (s == NS) printf("  [%.2f-%.2f]", 1e3 * a[ROUNDS * RR / 4], 1e3 * a[3 * ROUNDS * RR / 4]); }
      printf("   quads %lld\n", (long long)T[v].bh.nquad); }
  }
  return 0;
}
