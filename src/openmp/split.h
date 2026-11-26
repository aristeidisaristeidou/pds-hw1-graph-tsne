/* split.h (OpenMP) -- πώς μοιράζεται ένας βρόχος πάνω στις γραμμές ή στα σημεία.
 *
 * Το πρόβλημα: το κόστος μιας γραμμής είναι ανάλογο του βαθμού της, και στο
 * coPapersDBLP οι βαθμοί πάνε από 1 έως 3.299. Με ίσο αριθμό γραμμών ανά thread, ένα
 * thread παίρνει 2,2 φορές τα μη μηδενικά του μέσου όρου (16 threads), και οι άλλοι το
 * περιμένουν. Γι' αυτό το μοίρασμα είναι dynamic: κομμάτια γραμμών σε όποιο thread είναι
 * ελεύθερο, με μέγεθος από τον κανόνα της chunk_size παρακάτω. Το static έχασε· το guided
 * και τα «ίσα μη μηδενικά» δεν κέρδισαν (results/timings/omp_split_*.csv).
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

/* Πόσα μη μηδενικά πρέπει να έχει ένα κομμάτι γραμμών για να αξίζει το κόστος του να δοθεί
 * σε thread. Δύο σταθερές του ΜΗΧΑΝΗΜΑΤΟΣ, όχι του πίνακα:
 *   - το να πάρει ένα thread το επόμενο κομμάτι (ένα atomic σε κοινό μετρητή, που η γραμμή
 *     cache του πηγαινοέρχεται ανάμεσα στους πυρήνες) κοστίζει ~20 ns όταν όλοι ζητούν μαζί:
 *     com-Amazon με κομμάτια της 1 γραμμής, 1 εκατ. κομμάτια, +20 ms·
 *   - κάθε μη μηδενικό κοστίζει ~2 ns δουλειάς (έλξη, σειριακά: 2,2 ns).
 * Με 1.024 μη μηδενικά ένα κομμάτι είναι ~2 μs δουλειάς: ακόμα κι αν 16 threads ζητούν
 * ταυτόχρονα (16 x 20 ns), η ανάθεση μένει μικρό κλάσμα. Ο πίνακας μπαίνει μόνο στη
 * μετατροπή μη μηδενικών σε γραμμές, μέσω του μέσου βαθμού. Μετρημένο: κάτω από ~250-1.000
 * μη μηδενικά ανά κομμάτι το OpenMP αρχίζει να χάνει, το ίδιο όριο και στα τρία γραφήματα
 * (results/timings/grain_*.csv)· ο κανόνας δεν έχασε πουθενά από το σταθερό 64 και κέρδισε
 * 10-16% σε 4 από 14 περιπτώσεις (7 γραφήματα, μαζί συνθετικά με βαθμό 2-32). */
#define GRAIN_NNZ 1024

/* Πόσες μονάδες ανά κομμάτι, για βρόχο n μονάδων: η μεταβλητή περιβάλλοντος TSNE_GRAIN
 *   (κενή) ή rule  όσες χρειάζονται για ~GRAIN_NNZ δουλειάς (rule_chunk, το δίνει ο βρόχος),
 *                  αλλά όχι τόσες ώστε κάθε thread να έχει λιγότερα από ~8 κομμάτια (n / 8p)
 *   <αριθμός>      τόσες (π.χ. 64, για σύγκριση)
 * Το ίδιο και στο OpenCilk (src/cilk/grain.h). */
static inline int64_t chunk_size(int64_t n, int64_t rule_chunk) {
  const char *s = getenv("TSNE_GRAIN");
  if (!s || !strcmp(s, "rule")) {
    int64_t cap = n / (8 * (int64_t)omp_get_max_threads());
    int64_t g = rule_chunk < cap ? rule_chunk : cap;
    return g < 1 ? 1 : g;
  }
  int64_t g = atoll(s);
  return g > 0 ? g : 64;
}

/* Ορίζει το μοίρασμα (dynamic, chunk_size) για τον επόμενο βρόχο schedule(runtime),
 * εκτός αν ο χρήστης έδωσε OMP_SCHEDULE. Χωρίς αυτό η gcc θα έκανε dynamic,1: μία
 * μονάδα τη φορά, με μεγάλο κόστος συντονισμού. */
static inline void set_schedule(int64_t n, int64_t rule_chunk) {
  if (!getenv("OMP_SCHEDULE")) omp_set_schedule(omp_sched_dynamic, (int)chunk_size(n, rule_chunk));
}

/* Για βρόχο πάνω στις γραμμές του G: κάθε γραμμή κοστίζει περίπου τον βαθμό της. */
static inline void rows_schedule(const csr_t *G) {
  int64_t deg = G->n > 0 ? G->nnz / G->n : 1;
  set_schedule(G->n, (GRAIN_NNZ + deg - 1) / (deg > 0 ? deg : 1));
}

/* Για βρόχο πάνω σε n σημεία του walk: κάθε σημείο κοστίζει περίπου το ίδιο (~600
 * αλληλεπιδράσεις, ~1 μs), οπότε 64 σημεία είναι ήδη πολλή δουλειά. */
static inline void points_schedule(int64_t n) { set_schedule(n, 64); }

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
