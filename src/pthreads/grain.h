/* grain.h (Pthreads) -- πόσες μονάδες έχει κάθε κομμάτι της par_for (pool.h).
 *
 * Ο ίδιος κανόνας με το OpenMP και το Cilk (εξήγηση στο src/openmp/split.h): ~GRAIN_NNZ μη
 * μηδενικά ανά κομμάτι γραμμών (~2 μs δουλειάς, έναντι ~20 ns για να πάρει ένα thread το
 * κομμάτι από τον κοινό μετρητή), 64 σημεία ανά κομμάτι στο walk, και το πολύ n / 8p, ώστε
 * κάθε thread να έχει ~8 κομμάτια. Στα Pthreads ο μετρητής είναι δικός μας (pool.c), οπότε
 * ο κανόνας ελέγχεται ξανά (σημείο 3): TSNE_GRAIN=<αριθμός> δίνει σταθερό μέγεθος. */
#ifndef GRAIN_H
#define GRAIN_H
#include "tsne.h"
#include <stdlib.h>
#include <string.h>

#define GRAIN_NNZ 1024

/* Μονάδες ανά κομμάτι, για βρόχο n μονάδων με p threads· rule_chunk = όσες θέλει ο κανόνας. */
static inline int64_t chunk_size(int64_t n, int64_t rule_chunk, int p) {
  const char *s = getenv("TSNE_GRAIN");
  if (!s || !strcmp(s, "rule")) {
    int64_t cap = n / (8 * (int64_t)p);
    int64_t g = rule_chunk < cap ? rule_chunk : cap;
    return g < 1 ? 1 : g;
  }
  int64_t g = atoll(s);
  return g > 0 ? g : 64;
}

/* Γραμμές ανά κομμάτι για βρόχο πάνω στις γραμμές του G (κόστος ~ βαθμός). */
static inline int64_t rows_grain(const csr_t *G, int p) {
  int64_t deg = G->n > 0 ? G->nnz / G->n : 1;
  if (deg < 1) deg = 1;
  return chunk_size(G->n, (GRAIN_NNZ + deg - 1) / deg, p);
}

/* Σημεία ανά κομμάτι για το walk (κάθε σημείο κοστίζει περίπου το ίδιο, ~1 μs). */
static inline int64_t points_grain(int64_t n, int p) { return chunk_size(n, 64, p); }

/* Η πρώτη γραμμή i με ptr[i] >= pos (δυαδική αναζήτηση, το ptr μόνο αυξάνει). */
static inline int64_t first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* p συνεχόμενα μπλοκ γραμμών με περίπου ίσα μη μηδενικά: το μπλοκ t είναι οι γραμμές
 * first[t] ... first[t+1]-1 (για τους μετρητές της συμμετρικοποίησης). */
static inline void nnz_blocks(const csr_t *G, int p, int64_t *first) {
  first[0] = 0;
  for (int t = 1; t < p; t++) first[t] = first_row_at(G, G->nnz * t / p);
  first[p] = G->n;
}

#endif
