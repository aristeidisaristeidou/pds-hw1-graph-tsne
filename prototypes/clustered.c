/* clustered.c -- prototype, NOT part of the repository. Built against d69240b.
 * How the two trees of the repository (sequential) behave when part of the
 * points is crowded into a small blob (not exact duplicates): the points of a
 * graph, with a fraction f of them moved into a Gaussian blob of width sigma.
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -Isrc/common -Istarter $(pkg-config --cflags matio) \
 *     -o ../prototypes/clustered ../prototypes/clustered.c src/seq/tree_fixed.c \
 *     src/seq/tree_adaptive.c src/seq/walk.c src/common/check.c starter/data.c -lmatio -lm
 *   ../prototypes/clustered data/com-Amazon                                       */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 12345;
static double urand(void) { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return ((rng >> 11) + 0.5) / 9007199254740992.0; }
static double grand(void) { return sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand()); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
  state_t S;
  if (argc != 2 || read_state(argv[1], &S)) return 1;
  int64_t n = S.n;
  int L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < n) L++;
  double x0, y0, side; bounding_square(S.Y0, n, &x0, &y0, &side);
  double *Y = malloc(2 * n * 8), *Ff = malloc(2 * n * 8), *Fa = malloc(2 * n * 8);
  printf("== %s: n = %lld, fixed L = %d (leaf side %.4f), m = 16; adaptive m = 16, D = 16\n",
         argv[1], (long long)n, L, side / (1 << L));
  printf("  blob: fraction of points, width   | fixed: build+centers, walk (ms) | adaptive: build+centers, walk | fullest fixed leaf\n");
  const double frac[] = {0.0, 0.02, 0.10, 0.10}, sig[] = {0.0, 0.01, 0.01, 0.001};
  for (int c = 0; c < 4; c++) {
    memcpy(Y, S.Y0, 2 * n * 8);
    int64_t step = frac[c] > 0 ? (int64_t)(1.0 / frac[c]) : 0;
    double cx = x0 + 0.5 * side, cy = y0 + 0.5 * side;
    if (step) for (int64_t i = 0; i < n; i += step) { Y[2 * i] = cx + sig[c] * side * grand(); Y[2 * i + 1] = cy + sig[c] * side * grand(); }
    ftree_t F = {0}; atree_t A = {0};
    double tb[2][3], tw[2][3], Zf, Za;
    for (int r = 0; r < 3; r++) {
      double t0 = now(); ftree_build(&F, Y, n, L, 16); ftree_centers(&F); tb[0][r] = now() - t0;
      t0 = now(); bh_walk(&F.bh, S.theta, Ff, &Zf); tw[0][r] = now() - t0;
      t0 = now(); atree_build(&A, Y, n, 16, 16); atree_centers(&A); tb[1][r] = now() - t0;
      t0 = now(); bh_walk(&A.bh, S.theta, Fa, &Za); tw[1][r] = now() - t0;
    }
    int32_t fullest = 0;
    int64_t first = (((int64_t)1 << (2 * (L - 1))) - 1) / 3, cnt = (int64_t)1 << (2 * (L - 1));
    for (int64_t g = first; g < first + cnt; g++) for (int k = 0; k < 4; k++) if (F.bh.quad[g].count[k] > fullest) fullest = F.bh.quad[g].count[k];
    for (int v = 0; v < 2; v++) { qsort(tb[v], 3, 8, cmpd); qsort(tw[v], 3, 8, cmpd); }
    printf("  %4.0f%% of the points, %.3f x side  |  %6.2f  %9.1f             |  %6.2f  %9.1f        |  %6d   (fixed vs adaptive: F %.1e)\n",
           100 * frac[c], sig[c], 1e3 * tb[0][1], 1e3 * tw[0][1], 1e3 * tb[1][1], 1e3 * tw[1][1], fullest,
           rel_max_err(Ff, Fa, 2 * n));
    ftree_free(&F); atree_free(&A);
  }
  return 0;
}
