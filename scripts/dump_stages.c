/* dump_stages.c -- τα ενδιάμεσα αποτελέσματα μιας έκδοσης (beta, unif, cond, P, Fattr), για να
 * βρεθεί σε ποιο βήμα γεννιέται μια διαφορά ανάμεσα σε δύο εκδόσεις. Ο driver (main.c)
 * αποθηκεύει μόνο beta, Fattr, Frep, Z· εδώ και τα p_{j|i} (cond) και ο P.
 *
 *   make dump_stages
 *   CILK_NWORKERS=1 ./build/dump_stages_cilk data/k49_norm_10NN /tmp/a
 *   ./build/dump_stages_seq_clang data/k49_norm_10NN /tmp/b
 *   python3 scripts/compare_stages.py /tmp/a /tmp/b data/k49_norm_10NN
 *
 * Γράφει <φάκελος>/{beta,unif,cond,P,F}.bin (doubles όπως στη μνήμη). Το cond των ομοιόμορφων
 * γραμμών δεν γράφεται ποτέ (kernels.h, prow_conditional)· εδώ μένει 0 (calloc), ίδιο και στις
 * δύο εκδόσεις. Χρησιμοποιήθηκε για τη διαφορά Cilk / seq_clang στο k49 (CLAUDE.md, 27/11).
 */
#include "tsne.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>

static int dump(const char *dir, const char *name, const double *x, size_t k) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s.bin", dir, name);
  FILE *f = fopen(path, "wb");
  if (!f) { perror(path); return 1; }
  size_t w = fwrite(x, sizeof *x, k, f);
  fclose(f);
  return w != k;
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s data/<graph> <existing directory>\n", argv[0]); return 1; }
  graph_t W;
  state_t S;
  if (read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
  /* Η ίδια μετατροπή με το main.c: δείκτες 32-bit. */
  csr_t G = { W.n, W.nnz, W.colptr, malloc((size_t)W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  double *beta = calloc((size_t)G.n, sizeof(double)), *unif = calloc((size_t)G.n, sizeof(double));
  double *cond = calloc((size_t)G.nnz, sizeof(double)), *P = calloc((size_t)G.nnz, sizeof(double));
  double *F = calloc(2 * (size_t)G.n, sizeof(double));
  if (!G.idx || !beta || !unif || !cond || !P || !F) { fprintf(stderr, "out of memory\n"); return 1; }

  compute_conditional(&G, S.u, beta, cond, unif);
  symmetrize(&G, cond, unif, P);
  compute_attraction(&G, P, S.Y0, F);

  return dump(argv[2], "beta", beta, (size_t)G.n) || dump(argv[2], "unif", unif, (size_t)G.n) ||
         dump(argv[2], "cond", cond, (size_t)G.nnz) || dump(argv[2], "P", P, (size_t)G.nnz) ||
         dump(argv[2], "F", F, 2 * (size_t)G.n);
}
