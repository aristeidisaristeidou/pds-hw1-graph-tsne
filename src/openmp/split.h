/* split.h (OpenMP) -- πώς μοιράζεται ένας βρόχος πάνω στις γραμμές.
 *
 * Το πρόβλημα: το κόστος μιας γραμμής είναι ανάλογο του βαθμού της, και στο
 * coPapersDBLP οι βαθμοί πάνε από 1 έως 3.299. Με ίσο αριθμό γραμμών ανά thread,
 * ένα thread παίρνει 2,2 φορές τα μη μηδενικά του μέσου όρου (16 threads), και οι
 * άλλοι το περιμένουν. Δύο τρόποι, που επιλέγονται όταν ΤΡΕΧΕΙ το πρόγραμμα, ώστε
 * να συγκρίνονται χωρίς νέο build:
 *
 *   προεπιλογή      #pragma omp for schedule(runtime): αποφασίζει η μεταβλητή
 *                   περιβάλλοντος OMP_SCHEDULE, π.χ.
 *                     OMP_SCHEDULE=static       ίσος αριθμός γραμμών
 *                     OMP_SCHEDULE=dynamic,64   64 γραμμές τη φορά, σε όποιον
 *                                               είναι ελεύθερος
 *                     OMP_SCHEDULE=guided       μεγάλα κομμάτια, μετά μικρότερα
 *                   ΠΡΟΣΟΧΗ: χωρίς OMP_SCHEDULE η gcc κάνει dynamic,1, δηλαδή μία
 *                   γραμμή τη φορά, με μεγάλο κόστος συντονισμού.
 *   TSNE_SPLIT=nnz  κάθε thread ένα μπλοκ διαδοχικών γραμμών με περίπου ίσα
 *                   μη μηδενικά
 */
#ifndef SPLIT_H
#define SPLIT_H
#include "tsne.h"
#include <omp.h>
#include <stdlib.h>
#include <string.h>

/* 1 αν έχει οριστεί TSNE_SPLIT=nnz. */
static inline int split_by_nnz(void) {
  const char *s = getenv("TSNE_SPLIT");
  return s && !strcmp(s, "nnz");
}

/* Η πρώτη γραμμή i με ptr[i] >= pos, δηλαδή σε ποια γραμμή βρίσκεται το pos-οστό
 * μη μηδενικό. Δυαδική αναζήτηση: το ptr μόνο αυξάνει. */
static inline int64_t first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Οι γραμμές lo ... hi-1 του thread t από p: περίπου nnz/p μη μηδενικά. Το hi του
 * ενός είναι ακριβώς το lo του επόμενου, άρα δεν χάνεται ούτε διπλομετριέται
 * γραμμή. Κάνει δύο αναζητήσεις στο ptr: να μην καλείται μέσα σε βρόχο γραμμών. */
static inline void nnz_block(const csr_t *G, int t, int p, int64_t *lo, int64_t *hi) {
  *lo = t == 0 ? 0 : first_row_at(G, G->nnz * t / p);
  *hi = t == p - 1 ? G->n : first_row_at(G, G->nnz * (t + 1) / p);
}

#endif
