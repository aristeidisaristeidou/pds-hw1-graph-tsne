/* walk_stats.c -- prototype, NOT part of the repository. Built against 4f3e611.
 * Per point, for the adaptive tree of the repository (m = 16, D = 16): far
 * cells taken as one body, points summed directly, quads visited. Also the
 * median distance |i - j| between neighbours in the numbering of the graph.
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -Isrc/common -Istarter $(pkg-config --cflags matio) \
 *     -o ../prototypes/walk_stats ../prototypes/walk_stats.c src/seq/tree_adaptive.c \
 *     src/common/check.c starter/data.c -lmatio -lm                               */
#define _POSIX_C_SOURCE 200112L
#include "bh.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
static int cmpi(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
int main(int argc, char **argv) {
  graph_t W; state_t S;
  if (argc != 2 || read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  int64_t n = S.n;
  atree_t T = {0};
  atree_build(&T, S.Y0, n, 16, 16); atree_centers(&T);
  const bhtree_t *B = &T.bh;
  double open2[64]; open_distances(B->side, S.theta, B->levels, open2);
  long long far = 0, pts = 0, quads = 0;
  for (int64_t i = 0; i < n; i++) {
    double xi = B->xs[i], yi = B->ys[i];
    int32_t stack[BH_STACK]; int top = 0; stack[top++] = 0;
    while (top > 0) {
      const bhquad_t *Q = &B->quad[stack[--top]]; quads++;
      for (int c = 0; c < 4; c++) {
        if (Q->count[c] == 0) continue;
        double dx = xi - Q->cx[c], dy = yi - Q->cy[c];
        if (dx * dx + dy * dy > open2[Q->level]) far++;
        else if (Q->next[c] >= 0) stack[top++] = Q->next[c];
        else pts += Q->count[c];
      }
    }
  }
  int64_t *gap = malloc(W.nnz * 8);
  for (int64_t j = 0; j < W.n; j++)
    for (int64_t k = W.colptr[j]; k < W.colptr[j + 1]; k++) gap[k] = llabs(j - W.row[k]);
  qsort(gap, W.nnz, 8, cmpi);
  printf("%-24s per point: far cells %.0f, points summed %.0f, total %.0f; quads visited %.0f | median |i - j| %lld\n",
         argv[1], (double)far / n, (double)pts / n, (double)(far + pts) / n, (double)quads / n, (long long)gap[W.nnz / 2]);
  return 0;
}
