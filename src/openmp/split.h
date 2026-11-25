/* split.h (OpenMP) -- πώς μοιράζεται ένας βρόχος πάνω στις γραμμές ή στα σημεία.
 *
 * Το πρόβλημα: το κόστος μιας γραμμής είναι ανάλογο του βαθμού της, και στο
 * coPapersDBLP οι βαθμοί πάνε από 1 έως 3.299. Με ίσο αριθμό γραμμών ανά thread, ένα
 * thread παίρνει 2,2 φορές τα μη μηδενικά του μέσου όρου (16 threads), και οι άλλοι το
 * περιμένουν. Γι' αυτό η προεπιλογή είναι dynamic,64: 64 γραμμές τη φορά, σε όποιο
 * thread είναι ελεύθερο. Το static έχασε· τα υπόλοιπα dynamic, το guided και τα «ίσα
 * μη μηδενικά» δεν κέρδισαν σταθερά (results/timings/omp_split_*.csv).
 *
 * Όλοι αυτοί οι βρόχοι γράφονται με schedule(runtime), ώστε το μοίρασμα να αλλάζει
 * χωρίς νέο build, από τη μεταβλητή περιβάλλοντος OMP_SCHEDULE, π.χ.
 *   OMP_SCHEDULE=static       ίσος αριθμός γραμμών
 *   OMP_SCHEDULE=dynamic,256  256 τη φορά
 *   OMP_SCHEDULE=guided       μεγάλα κομμάτια στην αρχή, μετά μικρότερα
 */
#ifndef SPLIT_H
#define SPLIT_H
#include "tsne.h"
#include <omp.h>
#include <stdlib.h>
#include <string.h>

/* Ορίζει το dynamic,64, εκτός αν ο χρήστης έδωσε OMP_SCHEDULE. Χρειάζεται γιατί χωρίς
 * OMP_SCHEDULE η gcc κάνει dynamic,1: μία γραμμή τη φορά, με μεγάλο κόστος
 * συντονισμού. Καλείται πριν από κάθε βρόχο schedule(runtime). */
static inline void default_schedule(void) {
  if (!getenv("OMP_SCHEDULE")) omp_set_schedule(omp_sched_dynamic, 64);
}

/* Η πρώτη γραμμή i με ptr[i] >= pos, δηλαδή σε ποια γραμμή βρίσκεται το pos-οστό μη
 * μηδενικό. Δυαδική αναζήτηση: το ptr μόνο αυξάνει. */
static inline int64_t first_row_at(const csr_t *G, int64_t pos) {
  int64_t lo = 0, hi = G->n;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (G->ptr[mid] < pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Χωρίζει τις γραμμές σε p συνεχόμενα μπλοκ με περίπου ίσα μη μηδενικά: το μπλοκ t
 * είναι οι γραμμές first[t] ... first[t+1]-1 (το first έχει p + 1 θέσεις). Το
 * χρειάζονται οι μετρητές της συμμετρικοποίησης, που θέλουν συνεχόμενες γραμμές. */
static inline void nnz_blocks(const csr_t *G, int p, int64_t *first) {
  first[0] = 0;
  for (int t = 1; t < p; t++) first[t] = first_row_at(G, G->nnz * t / p);
  first[p] = G->n;
}

#endif
