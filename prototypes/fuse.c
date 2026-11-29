/* fuse.c -- πρωτότυπο (εκτός repo): συμμετρικοποίηση και έλξη σε ΕΝΑ πέρασμα.
 *
 * Η έλξη της γραμμής i θέλει μόνο τη γραμμή i του P και το Y. Η συμμετρικοποίηση μόλις
 * την υπολόγισε, άρα η έλξη μπορεί να γίνει στον ίδιο βρόχο: τα p_ij είναι ακόμα σε
 * καταχωρητές, και τα idx της γραμμής διαβάζονται μία φορά αντί για δύο. Γλιτώνουμε ένα
 * ολόκληρο διάβασμα δεικτών + P από τη μνήμη (coPapersDBLP: ~370 MB).
 *
 * Ο P γράφεται κανονικά (non-temporal, όπως στο repo): είναι μέρος του «υπολογίζω τον P»,
 * και τον χρειάζεται ο έλεγχος.
 *
 * Ίδια δομή με το repo (src/openmp/pmatrix.c, src/cilk/pmatrix.c): μετρητές σε p μπλοκ ή
 * δυαδική αναζήτηση, με τον ίδιο κανόνα (2p <= μέσος βαθμός των μη ομοιόμορφων γραμμών)
 * και το ίδιο grain. Αλλάζει μόνο ο πυρήνας ανά γραμμή.
 *
 * Σε κάθε γύρο τρέχουν εναλλάξ ολόκληρες εκτελέσεις: κανονικά (β, συμμ., έλξη, δέντρο,
 * κέντρα, walk, gradient, όλα του repo) και συγχωνευμένα (β, συμμ.+έλξη, τα υπόλοιπα του
 * repo). Ελέγχει ότι P και F_attr βγαίνουν ίδια bit προς bit.
 *
 * Build (από το graph-t-sne/, αφού `make openmp cilk`):
 *   gcc -std=gnu11 -O3 -march=native -ffp-contract=fast -fopenmp -DOMP -Isrc/openmp \
 *       -Isrc/common -Istarter $(pkg-config --cflags matio) ../prototypes/fuse.c \
 *       $(find build/openmp -name "*.o" ! -name main.o) $(pkg-config --libs matio) -lm \
 *       -o ../prototypes/fuse_omp
 *   /opt/opencilk-3.0.0/bin/clang (ίδιες σημαίες) -fopencilk -DCILK -Isrc/cilk ... \
 *       $(find build/cilk -name "*.o" ! -name main.o) ... -o ../prototypes/fuse_cilk
 * Τρέξιμο: OMP_NUM_THREADS=p ../prototypes/fuse_omp data/<graph> <γύροι>
 *          CILK_NWORKERS=p   ../prototypes/fuse_cilk data/<graph> <γύροι>
 */
#include "kernels.h"
#include "data.h"
#ifdef OMP
#include "split.h"
#endif
#ifdef CILK
#include "grain.h"
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Οι πυρήνες ανά γραμμή: prow_symmetrize(_search) + attraction_row μαζί ---- */

/* Το κοινό κομμάτι: γράφει το p_ij και προσθέτει τη συνεισφορά του στη δύναμη. Η πράξη
 * είναι ακριβώς ίδια με την attraction_row (ίδια σειρά), άρα και το F ίδιο bit προς bit. */
#define FUSED_STEP(v)                                                   \
  do {                                                                  \
    store_P(&P[k], (v), 1);                                             \
    double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];                  \
    double a = (v) / (1.0 + dx * dx + dy * dy);                         \
    fx += a * dx;                                                       \
    fy += a * dy;                                                       \
  } while (0)

static inline void fused_row_cursor(const csr_t *G, int64_t i, const double *cond,
                                    const double *unif, int64_t *cursor, double scale,
                                    double *P, const double *Y, double *F) {
  double pi = unif[i], xi = Y[2 * i], yi = Y[2 * i + 1], fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[cursor[j]++];
    FUSED_STEP((pij + pji) * scale);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

static inline void fused_row_search(const csr_t *G, int64_t i, const double *cond,
                                    const double *unif, double scale, double *P,
                                    const double *Y, double *F) {
  double pi = unif[i], xi = Y[2 * i], yi = Y[2 * i + 1], fx = 0.0, fy = 0.0;
  for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
    int64_t j = G->idx[k];
    double pij = pi != 0.0 ? pi : cond[k];
    double pji = unif[j];
    if (pji == 0.0) pji = cond[find_in_row(G, j, i)];
    FUSED_STEP((pij + pji) * scale);
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* Προετοιμασία των μετρητών της γραμμής j για τα p μπλοκ (ίδια με το repo). */
static int64_t *CUR;
static size_t CURcap;
static inline void cursor_setup_row(const csr_t *G, int64_t j, const int64_t *first, int p) {
  int64_t n = G->n, k = G->ptr[j], end = G->ptr[j + 1];
  if (end - k > 4 * p) {
    for (int s = 0; s < p; s++) {
      int64_t hi = end;
      while (k < hi) {
        int64_t mid = k + (hi - k) / 2;
        if (G->idx[mid] < first[s]) k = mid + 1;
        else hi = mid;
      }
      CUR[(size_t)s * n + j] = k;
    }
  } else {
    for (int s = 0; s < p; s++) {
      while (k < end && G->idx[k] < first[s]) k++;
      CUR[(size_t)s * n + j] = k;
    }
  }
}
static void cursors_alloc(int64_t n, int p) {
  if ((size_t)p * (size_t)n > CURcap) {
    free(CUR);
    CURcap = (size_t)p * (size_t)n;
    CUR = malloc(CURcap * sizeof *CUR);
    if (!CUR) { fprintf(stderr, "out of memory\n"); exit(1); }
  }
}

/* Ο κανόνας του repo: μετρητές αν 2p <= μέσος βαθμός των μη ομοιόμορφων γραμμών. */
static int use_cursors(const csr_t *G, const double *unif, int p) {
  int64_t rows = 0, degrees = 0;
  for (int64_t i = 0; i < G->n; i++)
    if (unif[i] == 0.0) { rows++; degrees += G->ptr[i + 1] - G->ptr[i]; }
  return rows > 0 && degrees >= 2 * (int64_t)p * rows;
}

#ifdef OMP
static int nworkers(void) { return omp_get_max_threads(); }
static void symmetrize_attract(const csr_t *G, const double *cond, const double *unif,
                               double *P, const double *Y, double *F) {
  rows_schedule(G);
  double scale = 1.0 / (2.0 * (double)G->n);
  int p = omp_get_max_threads();
  if (use_cursors(G, unif, p)) {
    cursors_alloc(G->n, p);
    int64_t first[p + 1];
    nnz_blocks(G, p, first);
    #pragma omp parallel num_threads(p)
    {
      int t = omp_get_thread_num();
      for (int64_t j = first[t]; j < first[t + 1]; j++)
        if (unif[j] == 0.0) cursor_setup_row(G, j, first, p);
      #pragma omp barrier
      int64_t *cursor = CUR + (size_t)t * G->n;
      for (int64_t i = first[t]; i < first[t + 1]; i++)
        fused_row_cursor(G, i, cond, unif, cursor, scale, P, Y, F);
      _mm_sfence();
    }
  } else {
    #pragma omp parallel
    {
      #pragma omp for schedule(runtime) nowait
      for (int64_t i = 0; i < G->n; i++) fused_row_search(G, i, cond, unif, scale, P, Y, F);
      _mm_sfence();
    }
  }
}
#endif

#ifdef CILK
static int nworkers(void) { return (int)__cilkrts_get_nworkers(); }
static void symmetrize_attract(const csr_t *G, const double *cond, const double *unif,
                               double *P, const double *Y, double *F) {
  double scale = 1.0 / (2.0 * (double)G->n);
  int p = (int)__cilkrts_get_nworkers();
  int64_t n = G->n;
  if (use_cursors(G, unif, p)) {
    cursors_alloc(n, p);
    int64_t first[p + 1];
    nnz_blocks(G, p, first);
    #pragma cilk grainsize 1
    cilk_for (int b = 0; b < p; b++)
      for (int64_t j = first[b]; j < first[b + 1]; j++)
        if (unif[j] == 0.0) cursor_setup_row(G, j, first, p);
    #pragma cilk grainsize 1
    cilk_for (int b = 0; b < p; b++) {
      int64_t *cursor = CUR + (size_t)b * n;
      for (int64_t i = first[b]; i < first[b + 1]; i++)
        fused_row_cursor(G, i, cond, unif, cursor, scale, P, Y, F);
      _mm_sfence();
    }
  } else {
    int64_t g = rows_grain(G);
    #pragma cilk grainsize 1
    cilk_for (int64_t c = 0; c < num_chunks(n, g); c++) {
      int64_t lo, hi;
      chunk_rows(c, g, n, &lo, &hi);
      for (int64_t i = lo; i < hi; i++) fused_row_search(G, i, cond, unif, scale, P, Y, F);
      _mm_sfence();
    }
  }
}
#endif

/* ---- Ο driver ---- */

enum { T_COND, T_SYM, T_ATTR, T_BUILD, T_CENTERS, T_WALK, T_GRAD, NPH };

typedef struct {
  const csr_t *G;
  const double *Y;
  double u, theta;
  double *beta, *unif, *cond, *P, *Fattr, *Frep, *grad, Z;
  atree_t at;
} run_t;

/* fused = 0: όπως το repo· 1: συμμ. + έλξη μαζί (ο χρόνος τους πάει στο T_SYM). */
static void run_once(run_t *r, int fused, double *t) {
  const csr_t *G = r->G;
  double t0;
  t0 = now(); compute_conditional(G, r->u, r->beta, r->cond, r->unif); t[T_COND] = now() - t0;
  if (fused) {
    t0 = now(); symmetrize_attract(G, r->cond, r->unif, r->P, r->Y, r->Fattr); t[T_SYM] = now() - t0;
    t[T_ATTR] = 0.0;
  } else {
    t0 = now(); symmetrize(G, r->cond, r->unif, r->P);       t[T_SYM] = now() - t0;
    t0 = now(); compute_attraction(G, r->P, r->Y, r->Fattr); t[T_ATTR] = now() - t0;
  }
  t0 = now(); atree_build(&r->at, r->Y, G->n, 16, 16); t[T_BUILD] = now() - t0;
  t0 = now(); atree_centers(&r->at);                 t[T_CENTERS] = now() - t0;
  t0 = now(); bh_walk(&r->at.bh, r->theta, r->Frep, &r->Z); t[T_WALK] = now() - t0;
  t0 = now(); compute_gradient(G->n, r->Fattr, r->Frep, r->grad); t[T_GRAD] = now() - t0;
}

static void *alloc(size_t count, size_t size) {
  void *p = malloc(count * size);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}
static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *x, int k) {
  qsort(x, (size_t)k, sizeof *x, cmp_double);
  return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]);
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s data/<graph> rounds\n", argv[0]); return 1; }
  const char *base = argv[1];
  int rounds = atoi(argv[2]);
  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, alloc((size_t)W.nnz, sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row);

  run_t r = { .G = &G, .Y = S.Y0, .u = S.u, .theta = S.theta };
  r.beta = alloc((size_t)G.n, sizeof(double));
  r.unif = alloc((size_t)G.n, sizeof(double));
  r.cond = alloc((size_t)G.nnz, sizeof(double));
  r.P = alloc((size_t)G.nnz, sizeof(double));
  r.Fattr = alloc(2 * (size_t)G.n, sizeof(double));
  r.Frep = alloc(2 * (size_t)G.n, sizeof(double));
  r.grad = alloc(2 * (size_t)G.n, sizeof(double));
  double *P0 = alloc((size_t)G.nnz, sizeof(double));
  double *F0 = alloc(2 * (size_t)G.n, sizeof(double));

  /* Δείγματα [τρόπος][φάση][γύρος] και σύνολα [τρόπος][γύρος]. */
  double *smp = alloc((size_t)2 * NPH * rounds, sizeof(double));
  double *tot = alloc((size_t)2 * rounds, sizeof(double));
  double t[NPH];

  run_once(&r, 0, t);                          /* προθέρμανση + τιμές αναφοράς */
  memcpy(P0, r.P, (size_t)G.nnz * sizeof(double));
  memcpy(F0, r.Fattr, 2 * (size_t)G.n * sizeof(double));
  run_once(&r, 1, t);

  int same = 1;
  for (int k = 0; k < rounds; k++)
    for (int f = 0; f < 2; f++) {
      memset(r.Fattr, 0, 2 * (size_t)G.n * sizeof(double));   /* να μη μείνει το παλιό */
      run_once(&r, f, t);
      double s = 0.0;
      for (int ph = 0; ph < NPH; ph++) { smp[((size_t)f * NPH + ph) * rounds + k] = t[ph]; s += t[ph]; }
      tot[(size_t)f * rounds + k] = s;
      if (memcmp(r.P, P0, (size_t)G.nnz * sizeof(double)) ||
          memcmp(r.Fattr, F0, 2 * (size_t)G.n * sizeof(double))) same = 0;
    }

  printf("%s n=%lld nnz=%lld p=%d rounds=%d: P and F_attr %s\n", base, (long long)G.n,
         (long long)G.nnz, nworkers(), rounds, same ? "bitwise identical" : "DIFFERENT");
  for (int f = 0; f < 2; f++) {
    double m[NPH];
    for (int ph = 0; ph < NPH; ph++) m[ph] = 1e3 * median(smp + ((size_t)f * NPH + ph) * rounds, rounds);
    double T = 1e3 * median(tot + (size_t)f * rounds, rounds);
    printf("  %-6s beta %7.2f  sym %7.2f  attr %7.2f  sym+attr %7.2f  tree+walk+grad %7.2f  total %7.2f\n",
           f ? "fused" : "normal", m[T_COND], m[T_SYM], m[T_ATTR], m[T_SYM] + m[T_ATTR],
           m[T_BUILD] + m[T_CENTERS] + m[T_WALK] + m[T_GRAD], T);
    printf("csv,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", base,
#ifdef OMP
           "omp",
#else
           "cilk",
#endif
           nworkers(), f, m[T_COND], m[T_SYM], m[T_ATTR],
           m[T_BUILD] + m[T_CENTERS] + m[T_WALK] + m[T_GRAD], T);
  }
  return 0;
}
