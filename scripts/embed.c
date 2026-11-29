/* embed.c -- η προαιρετική «εικόνα» της εκφώνησης («Optional: see the picture»): συνεχίζει τον t-SNE
 * από το Y0 για N επαναλήψεις με ΤΟ ΔΙΚΟ ΜΑΣ gradient και γράφει το τελικό Y.
 *
 *   make embed
 *   TSNE_THREADS=15 ./build/embed_pthreads data/k49_norm_10NN 500 results/embedding/k49_norm_10NN.bin
 *   python3 scripts/plot_embedding.py k49_norm_10NN results/embedding/k49_norm_10NN.bin figures
 *
 * Χτίζεται με τα object files μιας έκδοσης (χωρίς το main.o), όπως το crossover.c: τα εκτελέσιμα των
 * μετρήσεων δεν αλλάζουν καθόλου. Δεν χρονομετρεί φάσεις· δεν είναι μέτρηση.
 *
 * Ο πλήρης t-SNE: ο P υπολογίζεται ΜΙΑ φορά (β με διχοτόμηση, συμμετρικοποίηση). Μετά, σε κάθε
 * επανάληψη, το gradient στη θέση που βρίσκονται ΤΩΡΑ τα σημεία: έλξη, ΝΕΟ δέντρο (τα σημεία
 * μετακινήθηκαν), κέντρα, walk, g = 4 (F_attr - F_rep). Και η μετακίνηση, με τον κανόνα της εκφώνησης
 * (momentum και ένα «gain» ανά σημείο, [1, Sec. 5.2] με μία αλλαγή):
 *     gain_i = gain_i + 0.2   αν g_i . v_i < 0 (το gradient γύρισε: προχωράμε προς σωστή κατεύθυνση)
 *            = 0.8 gain_i      αλλιώς,                       ποτέ κάτω από 0.01
 *     v_i    = 0.8 v_i - 200 gain_i g_i
 *     y_i    = y_i + v_i
 * με v_i = 0, gain_i = 1 στην αρχή. Το g_i . v_i είναι εσωτερικό γινόμενο των δύο διανυσμάτων του
 * επιπέδου (ΕΝΑ gain ανά σημείο, όχι ένα ανά συντεταγμένη όπως στο [1]: αυτό ζωγραφίζει σταυρό στους
 * άξονες σε μεγάλα γραφήματα, λέει η εκφώνηση). Το Y0 είναι ήδη η κατάσταση μετά από 300 επαναλήψεις
 * (χωρίς early exaggeration εδώ, όπως και στην εκφώνηση). */
#include "tsne.h"
#include "data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void *xmalloc(size_t n) {
  void *p = malloc(n);
  if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
  return p;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s data/<graph> <iterations> <output Y.bin>\n", argv[0]);
    return 1;
  }
  const char *base = argv[1], *out = argv[3];
  int iters = atoi(argv[2]);

  /* ---- Διάβασμα: όπως στον driver (src/common/main.c) ---- */
  graph_t W; state_t S;
  if (read_graph(base, &W) || read_state(base, &S)) return 1;
  if (S.n != W.n || W.n > INT32_MAX) { fprintf(stderr, "bad sizes\n"); return 1; }
  csr_t G = { W.n, W.nnz, W.colptr, xmalloc((size_t)W.nnz * sizeof(int32_t)), W.val };
  for (int64_t k = 0; k < G.nnz; k++) G.idx[k] = (int32_t)W.row[k];
  free(W.row);
  const int64_t n = G.n;

  /* ---- Ο P, μία φορά ---- */
  double *beta = xmalloc((size_t)n * sizeof(double)), *unif = xmalloc((size_t)n * sizeof(double));
  double *cond = xmalloc((size_t)G.nnz * sizeof(double)), *P = xmalloc((size_t)G.nnz * sizeof(double));
  double t0 = now();
  compute_conditional(&G, S.u, beta, cond, unif);
  symmetrize(&G, cond, unif, P);
  printf("%s: n = %lld, P in %.1f ms; %d iterations\n", base, (long long)n, 1e3 * (now() - t0), iters);

  /* ---- Οι επαναλήψεις ---- */
  double *Y = S.Y0;                                  /* συνεχίζουμε πάνω στο ίδιο το Y0 */
  double *Fattr = xmalloc(2 * (size_t)n * sizeof(double)), *Frep = xmalloc(2 * (size_t)n * sizeof(double));
  double *g = xmalloc(2 * (size_t)n * sizeof(double));
  double *v = calloc(2 * (size_t)n, sizeof(double)), *gain = xmalloc((size_t)n * sizeof(double));
  if (!v) { fprintf(stderr, "out of memory\n"); return 1; }
  for (int64_t i = 0; i < n; i++) gain[i] = 1.0;
  atree_t at = {0};
  double Z = 0.0;
  t0 = now();
  for (int it = 1; it <= iters; it++) {
    compute_attraction(&G, P, Y, Fattr);
    atree_build(&at, Y, n, 16, 16);                  /* m = 16, D = 16, όπως στις μετρήσεις */
    atree_centers(&at);
    bh_walk(&at.bh, S.theta, Frep, &Z);
    compute_gradient(n, Fattr, Frep, g);
    /* Η μετακίνηση είναι O(n) και φθηνή (~1 ms στο coPapersDBLP) μπροστά στο gradient: σειριακή. */
    double gnorm = 0.0;
    for (int64_t i = 0; i < n; i++) {
      double gx = g[2 * i], gy = g[2 * i + 1];
      gnorm += gx * gx + gy * gy;
      double dot = gx * v[2 * i] + gy * v[2 * i + 1];
      gain[i] = dot < 0.0 ? gain[i] + 0.2 : 0.8 * gain[i];
      if (gain[i] < 0.01) gain[i] = 0.01;
      v[2 * i] = 0.8 * v[2 * i] - 200.0 * gain[i] * gx;
      v[2 * i + 1] = 0.8 * v[2 * i + 1] - 200.0 * gain[i] * gy;
      Y[2 * i] += v[2 * i];
      Y[2 * i + 1] += v[2 * i + 1];
    }
    if (it == 1 || it % 50 == 0 || it == iters)
      printf("  iteration %4d: |gradient| = %.3e, Z = %.4e, %.1f s\n", it, sqrt(gnorm), Z, now() - t0);
  }

  /* ---- Το τελικό Y: 2n doubles, (x, y) ανά σημείο, όπως το Y0 στη μνήμη ---- */
  FILE *f = fopen(out, "wb");
  if (!f || fwrite(Y, sizeof(double), 2 * (size_t)n, f) != 2 * (size_t)n) {
    fprintf(stderr, "cannot write %s\n", out);
    return 1;
  }
  fclose(f);
  printf("wrote %s\n", out);
  atree_free(&at);
  return 0;
}
