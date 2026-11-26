/* grain.h (OpenCilk) -- πώς μοιράζεται ένας βρόχος πάνω στις γραμμές ή στα σημεία.
 *
 * Στο Cilk δεν μοιράζουμε εμείς δουλειά σε threads. Το cilk_for κόβει τον βρόχο στα
 * δύο, και πάλι στα δύο, μέχρι κομμάτια μεγέθους «grainsize». Κάθε worker (το
 * αντίστοιχο του thread) δουλεύει ένα κομμάτι, και όποιος τελειώσει πρώτος «κλέβει»
 * δουλειά που περιμένει σε άλλον (work stealing). Έτσι οι μακριές γραμμές του
 * coPapersDBLP μοιράζονται μόνες τους, χωρίς να ορίσουμε εμείς schedule.
 *
 * Το μέγεθος του κομματιού μετρά: αν είναι μικρό, κοστίζουν οι κλοπές· αν είναι
 * μεγάλο, μένουν workers χωρίς δουλειά στο τέλος. Γράφουμε εμείς τον βρόχο σε
 * κομμάτια (cilk_for πάνω στα κομμάτια, με grainsize 1), για δύο λόγους: για να
 * ορίζουμε το μέγεθος, και επειδή οι non-temporal εγγραφές του P θέλουν ένα _mm_sfence()
 * στο τέλος της δουλειάς κάθε worker· με κομμάτια μπαίνει ένα ανά κομμάτι. (Ένα sfence
 * μετά από κάθε γραμμή κόστιζε 33 ms έναντι 6 στη συμμετρικοποίηση του com-Amazon.)
 * Η μεταβλητή περιβάλλοντος TSNE_GRAIN διαλέγει το μέγεθος χωρίς νέο build:
 *   (κενή) ή rule         ~GRAIN_NNZ μη μηδενικά ανά κομμάτι γραμμών (64 σημεία στο walk),
 *                         το πολύ n / (8 workers): ο ίδιος κανόνας με το OpenMP, όπου
 *                         εξηγείται γιατί (src/openmp/split.h)· στο Cilk το grain σχεδόν δεν
 *                         έχει σημασία, ο κανόνας κρατά απλώς τις δύο εκδόσεις ίδιες
 *   TSNE_GRAIN=<αριθμός>  τόσες γραμμές
 *   TSNE_GRAIN=auto       όσες θα διάλεγε το ίδιο το Cilk: min(2048, n / (8 workers))
 */
#ifndef GRAIN_H
#define GRAIN_H
#include "tsne.h"
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#include <stdlib.h>
#include <string.h>

/* Βλ. το ίδιο στο src/openmp/split.h. */
#define GRAIN_NNZ 1024

/* Μονάδες ανά κομμάτι, για βρόχο n μονάδων· rule_chunk = πόσες θέλει ο κανόνας «rule». */
static inline int64_t chunk_size(int64_t n, int64_t rule_chunk) {
  const char *s = getenv("TSNE_GRAIN");
  int64_t cap = n / (8 * (int64_t)__cilkrts_get_nworkers());
  if (s && !strcmp(s, "auto")) {
    int64_t g = cap;
    return g < 1 ? 1 : g > 2048 ? 2048 : g;
  }
  if (!s || !strcmp(s, "rule")) {
    int64_t g = rule_chunk < cap ? rule_chunk : cap;
    return g < 1 ? 1 : g;
  }
  int64_t g = atoll(s);
  return g > 0 ? g : 64;
}

/* Γραμμές ανά κομμάτι για βρόχο πάνω στις γραμμές του G (κόστος ~ βαθμός). */
static inline int64_t rows_grain(const csr_t *G) {
  int64_t deg = G->n > 0 ? G->nnz / G->n : 1;
  if (deg < 1) deg = 1;
  return chunk_size(G->n, (GRAIN_NNZ + deg - 1) / deg);
}

/* Σημεία ανά κομμάτι για το walk (κάθε σημείο κοστίζει περίπου το ίδιο). */
static inline int64_t points_grain(int64_t n) { return chunk_size(n, 64); }

/* Πόσα κομμάτια των g γραμμών χρειάζονται για n γραμμές (το τελευταίο μπορεί να
 * είναι μικρότερο). */
static inline int64_t num_chunks(int64_t n, int64_t g) { return (n + g - 1) / g; }

/* Το κομμάτι c: οι γραμμές *lo ... *hi-1. */
static inline void chunk_rows(int64_t c, int64_t g, int64_t n, int64_t *lo, int64_t *hi) {
  *lo = c * g;
  *hi = *lo + g < n ? *lo + g : n;
}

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

/* p συνεχόμενα μπλοκ γραμμών με περίπου ίσα μη μηδενικά: το μπλοκ b είναι οι γραμμές
 * first[b] ... first[b+1]-1 (p + 1 θέσεις). Το ίδιο με το OpenMP. */
static inline void nnz_blocks(const csr_t *G, int p, int64_t *first) {
  first[0] = 0;
  for (int b = 1; b < p; b++) first[b] = first_row_at(G, G->nnz * b / p);
  first[p] = G->n;
}

#endif
