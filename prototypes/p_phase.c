/* p_phase.c -- prototype, NOT part of the repository. Built against bcdee0f.
 * Phase 1 (P from W): (a) how many entropy evaluations the bisection needs per
 * row; (b) whether uniform rows should skip writing cond (p_{j|i} = 1/d_i is
 * known from unif[i]): saves a write and a read of nnz doubles.
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -Isrc/common -Istarter -c -o /tmp/claude-1000/pp_main.o ../prototypes/p_phase.c
 *   gcc -std=gnu11 -O3 -march=native -ffast-math -Isrc/common -c -o /tmp/claude-1000/pp_bis.o ../prototypes/p_phase.c -DBISECT_ONLY
 *   gcc -o ../prototypes/p_phase /tmp/claude-1000/pp_main.o /tmp/claude-1000/pp_bis.o src/common/bisect.c ... (see the commands used) */
#define _POSIX_C_SOURCE 200112L
#include "kernels.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef BISECT_ONLY
/* A copy of bisect_row that counts entropy evaluations (built with -ffast-math). */
long long EVALS;
static double entropy(const double *lr, int64_t d, double beta) {
  double S = 0.0, T = 0.0;
  for (int64_t k = 0; k < d; k++) { double e = exp(beta * lr[k]); S += e; T += e * lr[k]; }
  return log(S) - beta * T / S;
}
double bisect_row_counted(const double *w, int64_t d, double wmax, double target, double *c, int *steps) {
  for (int64_t k = 0; k < d; k++) c[k] = log(w[k] / wmax);
  double lo = 0.0, hi = 0.0, beta = 1.0; int bracketed = 0, s = 0;
  for (int step = 0; step < 100; step++) {
    double H = entropy(c, d, beta); s++;
    if (fabs(H - target) < 1e-5) break;
    if (H > target) { lo = beta; beta = bracketed ? 0.5 * (lo + hi) : 2.0 * beta; }
    else { hi = beta; bracketed = 1; beta = 0.5 * (lo + hi); }
  }
  double S = 0.0;
  for (int64_t k = 0; k < d; k++) { c[k] = exp(beta * c[k]); S += c[k]; }
  for (int64_t k = 0; k < d; k++) c[k] /= S;
  *steps = s;
  return beta;
}
#else
double bisect_row_counted(const double *w, int64_t d, double wmax, double target, double *c, int *steps);

static char FL[64 << 20];
static void flush(void) { memset(FL, 1, sizeof FL); }

/* (b) step 1 without writing cond for uniform rows */
static void cond_skip(const csr_t *G, double u, double *beta, double *cond, double *unif) {
  for (int64_t i = 0; i < G->n; i++) {
    int64_t start = G->ptr[i], d = G->ptr[i + 1] - start;
    const double *w = G->val + start;
    unif[i] = 0.0; beta[i] = 0.0;
    if (d == 0) continue;
    double wmax = w[0], wmin = w[0];
    int uniform = (double)d <= u;
    if (!uniform) { for (int64_t k = 1; k < d; k++) { if (w[k] > wmax) wmax = w[k]; if (w[k] < wmin) wmin = w[k]; } uniform = wmax == wmin; }
    if (uniform) { unif[i] = 1.0 / (double)d; continue; }
    beta[i] = bisect_row(w, d, wmax, log(u), cond + start);
  }
}
static void sym_skip(const csr_t *G, const double *cond, const double *unif, double *P) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);
  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t i = 0; i < G->n; i++) {
    double pi = unif[i];
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      double pij = pi != 0.0 ? pi : cond[k];
      double pji = unif[j];
      if (pji == 0.0) pji = cond[cursor[j]++];
      P[k] = (pij + pji) * scale;
    }
  }
  free(cursor);
}
static void sym_repo(const csr_t *G, const double *cond, const double *unif, double *P) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);
  double scale = 1.0 / (2.0 * (double)G->n);
  for (int64_t i = 0; i < G->n; i++) prow_symmetrize(G, i, cond, unif, cursor, scale, P);
  free(cursor);
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
  graph_t W; state_t S;
  if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  csr_t G = { W.n, W.nnz, W.colptr, malloc(W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  int64_t n = G.n, nnz = G.nnz;
  double *beta = malloc(n * 8), *unif = malloc(n * 8), *cond = malloc(nnz * 8), *P = malloc(nnz * 8), *P2 = malloc(nnz * 8);
  printf("== %s: n = %lld, nnz = %lld\n", argv[1], (long long)n, (long long)nnz);

  /* (a) entropy evaluations per non-uniform row */
  long long rows = 0, evals = 0, ent = 0; int smin = 1000, smax = 0; int hist[101] = {0};
  for (int64_t i = 0; i < n; i++) {
    int64_t start = G.ptr[i], d = G.ptr[i + 1] - start;
    const double *w = G.val + start;
    double wmax = w[0], wmin = w[0];
    for (int64_t k = 1; k < d; k++) { if (w[k] > wmax) wmax = w[k]; if (w[k] < wmin) wmin = w[k]; }
    if ((double)d <= S.u || wmax == wmin) continue;
    int s; bisect_row_counted(w, d, wmax, log(S.u), cond + start, &s);
    rows++; evals += s; ent += (long long)s * d; hist[s]++;
    if (s < smin) smin = s; if (s > smax) smax = s;
  }
  if (rows) {
    printf("(a) bisection: %lld rows, entropy evaluations per row: mean %.1f, min %d, max %d; exp() calls: %lld (= %.1f per nonzero of those rows)\n",
           rows, (double)evals / rows, smin, smax, ent, (double)ent / (double)(ent / ((double)evals / rows)));
    printf("    rows that hit the 100-step limit: %d\n", hist[100]);
  } else printf("(a) bisection: no non-uniform rows\n");

  /* (b) repo (cond written for every row) vs skip (uniform rows write nothing) */
  enum { R = 15 };
  double t[4][R];
  for (int r = 0; r < R; r++) {
    double t0;
    flush(); t0 = now(); compute_conditional(&G, S.u, beta, cond, unif); t[0][r] = now() - t0;
    flush(); t0 = now(); sym_repo(&G, cond, unif, P); t[1][r] = now() - t0;
    flush(); t0 = now(); cond_skip(&G, S.u, beta, cond, unif); t[2][r] = now() - t0;
    flush(); t0 = now(); sym_skip(&G, cond, unif, P2); t[3][r] = now() - t0;
  }
  for (int v = 0; v < 4; v++) qsort(t[v], R, sizeof(double), cmpd);
  printf("(b) ms, median of %d, caches flushed before each step:\n", R);
  printf("    repo: beta+cond %.2f + symmetrize %.2f = %.2f\n", 1e3 * t[0][R / 2], 1e3 * t[1][R / 2], 1e3 * (t[0][R / 2] + t[1][R / 2]));
  printf("    skip: beta+cond %.2f + symmetrize %.2f = %.2f   max |P - P_repo| = %.1e\n", 1e3 * t[2][R / 2], 1e3 * t[3][R / 2],
         1e3 * (t[2][R / 2] + t[3][R / 2]), max_abs_diff(P, P2, nnz));
  return 0;
}
#endif
