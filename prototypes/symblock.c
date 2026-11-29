/* symblock.c -- πρωτότυπο (27/11 βράδυ): η συμμετρικοποίηση με propagation blocking, έναντι
 * της σημερινής (symmetrize της έκδοσης OpenMP: μετρητές ή δυαδική, με τον κανόνα της).
 *
 * Γιατί: για κάθε στοιχείο (i, j) με τη γραμμή j μη ομοιόμορφη, η σημερινή διαβάζει το p_{i|j}
 * σε τυχαίο σημείο του cond (nnz doubles· 160 MB στο synth1M_w): μία αναμονή μνήμης ανά
 * στοιχείο, και η φάση επιταχύνεται μόνο 1,2-1,3x.
 *
 * Blocking (Beamer, Asanovic, Patterson 2017), δύο περάσματα:
 *   0. μέτρημα: πόσες τιμές στέλνει κάθε μπλοκ γραμμών-πηγών σε κάθε κάδο (prefix sum -> θέσεις)
 *   1. μοίρασμα: για κάθε μη ομοιόμορφη γραμμή j με τη σειρά, κάθε τιμή cond[q] (το p_{i|j}
 *      της θέσης (j, i)) γράφεται στον κάδο της γραμμής προορισμού i, μαζί με το i
 *   2. τοποθέτηση: ανά κάδο (λίγες γραμμές, χωράνε στην cache). Οι τιμές φτάνουν σε κάθε
 *      γραμμή i με αύξουσα σειρά j, δηλαδή με τη σειρά των στοιχείων της: ένας μετρητής
 *      cur[i] ανά γραμμή, που προσπερνά τις στήλες με ομοιόμορφη γραμμή (εκεί unif[j]).
 *      Ο P γράφεται κατευθείαν: (p_{j|i} + p_{i|j}) * scale, ίδιες πράξεις με σήμερα.
 * Κάδοι: B, με ~ίσα μη μηδενικά (γραμμές προορισμού). Μπλοκ πηγών: p, με ίσα μη μηδενικά.
 *
 *   gcc -Isrc/common -Isrc/openmp -Istarter $(pkg-config --cflags matio) -std=gnu11 -O3 \
 *       -march=native -ffp-contract=fast -fopenmp -o ../prototypes/symblock ../prototypes/symblock.c \
 *       <τα .o του build/openmp εκτός από το main.o> $(pkg-config --libs matio) -lm
 *   OMP_NUM_THREADS=15 ../prototypes/symblock data/<γράφημα> B1 [B2 ...]   (από τη ρίζα του repo)
 * Γραμμή csv: symblock,γράφημα,p,μέθοδος,B,ms (διάμεσος 7 εκτελέσεων),ίδιος P (1/0). */
#include "tsne.h"
#include "kernels.h"
#include "data.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static int64_t first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

typedef struct {
  int B, nb;
  int64_t *bstart;      /* B + 1: οι γραμμές του κάδου b είναι bstart[b] .. bstart[b+1]-1 */
  uint16_t *bin_of;     /* n: ο κάδος κάθε γραμμής προορισμού */
  int64_t *first;       /* nb + 1: τα μπλοκ γραμμών-πηγών */
  int64_t *off;         /* nb x B: πλήθη, μετά θέσεις */
  int64_t *istart;      /* B + 1: οι τιμές του κάδου b είναι istart[b] .. istart[b+1]-1 */
  int32_t *dst;         /* οι τιμές: γραμμή προορισμού */
  double *val;          /*           και το p_{i|j} */
  int64_t *cur;         /* n */
} blk_t;

static void symmetrize_blocked(const csr_t *G, const double *cond, const double *unif, double *P,
                               blk_t *k) {
  const int64_t n = G->n;
  const int B = k->B, nb = k->nb;
  const double scale = 1.0 / (2.0 * (double)n);
  /* κάδοι με ίσα μη μηδενικά, και ο κάδος κάθε γραμμής */
  k->bstart[0] = 0;
  for (int b = 1; b < B; b++) k->bstart[b] = first_row_at(G, G->nnz * b / B);
  k->bstart[B] = n;
  #pragma omp parallel for schedule(static)
  for (int b = 0; b < B; b++)
    for (int64_t r = k->bstart[b]; r < k->bstart[b + 1]; r++) k->bin_of[r] = (uint16_t)b;
  k->first[0] = 0;
  for (int s = 1; s < nb; s++) k->first[s] = first_row_at(G, G->nnz * s / nb);
  k->first[nb] = n;

  /* 0. μέτρημα */
  #pragma omp parallel for schedule(static, 1) num_threads(nb)
  for (int s = 0; s < nb; s++) {
    int64_t *c = k->off + (size_t)s * B;
    memset(c, 0, (size_t)B * sizeof *c);
    for (int64_t j = k->first[s]; j < k->first[s + 1]; j++) {
      if (unif[j] != 0.0) continue;
      for (int64_t q = G->ptr[j]; q < G->ptr[j + 1]; q++) c[k->bin_of[G->idx[q]]]++;
    }
  }
  /* prefix: κάδος πρώτα, μετά μπλοκ (οι τιμές του κάδου b συνεχόμενες, με αύξουσα j) */
  int64_t pos = 0;
  for (int b = 0; b < B; b++) {
    k->istart[b] = pos;
    for (int s = 0; s < nb; s++) {
      int64_t t = k->off[(size_t)s * B + b];
      k->off[(size_t)s * B + b] = pos;
      pos += t;
    }
  }
  k->istart[B] = pos;
  /* 1. μοίρασμα */
  #pragma omp parallel for schedule(static, 1) num_threads(nb)
  for (int s = 0; s < nb; s++) {
    int64_t *o = k->off + (size_t)s * B;
    for (int64_t j = k->first[s]; j < k->first[s + 1]; j++) {
      if (unif[j] != 0.0) continue;
      for (int64_t q = G->ptr[j]; q < G->ptr[j + 1]; q++) {
        int32_t i = G->idx[q];
        int64_t t = o[k->bin_of[i]]++;
        k->dst[t] = i;
        k->val[t] = cond[q];
      }
    }
  }
  /* 2. τοποθέτηση, ανά κάδο */
  #pragma omp parallel for schedule(dynamic, 1)
  for (int b = 0; b < B; b++) {
    for (int64_t r = k->bstart[b]; r < k->bstart[b + 1]; r++) k->cur[r] = G->ptr[r];
    for (int64_t t = k->istart[b]; t < k->istart[b + 1]; t++) {
      int32_t i = k->dst[t];
      double pi = unif[i];
      int64_t q = k->cur[i];
      int32_t j;
      while (unif[j = G->idx[q]] != 0.0) {          /* στήλη με ομοιόμορφη γραμμή: unif[j] */
        P[q] = ((pi != 0.0 ? pi : cond[q]) + unif[j]) * scale;
        q++;
      }
      P[q] = ((pi != 0.0 ? pi : cond[q]) + k->val[t]) * scale;
      k->cur[i] = q + 1;
    }
    for (int64_t r = k->bstart[b]; r < k->bstart[b + 1]; r++) {   /* οι υπόλοιπες (ομοιόμορφες) */
      double pi = unif[r];
      for (int64_t q = k->cur[r]; q < G->ptr[r + 1]; q++)
        P[q] = ((pi != 0.0 ? pi : cond[q]) + unif[G->idx[q]]) * scale;
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s data/<graph> B1 [B2 ...]\n", argv[0]); return 1; }
  graph_t W;
  state_t S;
  if (read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  csr_t G = {W.n, W.nnz, W.colptr, malloc((size_t)W.nnz * sizeof(int32_t)), W.val};
  for (int64_t q = 0; q < G.nnz; q++) G.idx[q] = (int32_t)W.row[q];
  free(W.row);
  const char *name = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
  int p = omp_get_max_threads();
  int64_t n = G.n;
  double *beta = malloc(n * 8), *unif = malloc(n * 8), *cond = malloc(G.nnz * 8);
  double *Pref = malloc(G.nnz * 8), *P = malloc(G.nnz * 8);
  compute_conditional(&G, S.u, beta, cond, unif);
  int64_t nu = 0;
  for (int64_t i = 0; i < n; i++) if (unif[i] == 0.0) nu += G.ptr[i + 1] - G.ptr[i];

  blk_t k = {0};
  k.nb = p;
  k.bin_of = malloc(n * sizeof *k.bin_of);
  k.first = malloc((p + 1) * sizeof *k.first);
  k.dst = malloc((nu > 0 ? nu : 1) * sizeof *k.dst);
  k.val = malloc((nu > 0 ? nu : 1) * sizeof *k.val);
  k.cur = malloc(n * sizeof *k.cur);
  fprintf(stderr, "%s: n %lld, nnz %lld, non-uniform nnz %.0f%%, p %d\n", name, (long long)n,
          (long long)G.nnz, 100.0 * nu / G.nnz, p);

  enum { R = 7 };
  double t[R];
  symmetrize(&G, cond, unif, Pref);                                  /* προθέρμανση */
  for (int r = 0; r < R; r++) {
    double t0 = now();
    symmetrize(&G, cond, unif, Pref);
    t[r] = now() - t0;
  }
  qsort(t, R, sizeof *t, cmpd);
  printf("symblock,%s,%d,current,0,%.3f,1\n", name, p, 1e3 * t[R / 2]);
  fflush(stdout);
  for (int a = 2; a < argc; a++) {
    k.B = atoi(argv[a]);
    if (k.B < 1 || k.B > 65535) continue;
    k.bstart = realloc(k.bstart, (k.B + 1) * sizeof *k.bstart);
    k.istart = realloc(k.istart, (k.B + 1) * sizeof *k.istart);
    k.off = realloc(k.off, (size_t)p * k.B * sizeof *k.off);
    memset(P, 0, G.nnz * 8);
    symmetrize_blocked(&G, cond, unif, P, &k);                        /* προθέρμανση */
    int same = memcmp(P, Pref, G.nnz * 8) == 0;
    for (int r = 0; r < R; r++) {
      double t0 = now();
      symmetrize_blocked(&G, cond, unif, P, &k);
      t[r] = now() - t0;
    }
    qsort(t, R, sizeof *t, cmpd);
    printf("symblock,%s,%d,blocked,%d,%.3f,%d\n", name, p, k.B, 1e3 * t[R / 2], same);
    fflush(stdout);
  }
  return 0;
}
