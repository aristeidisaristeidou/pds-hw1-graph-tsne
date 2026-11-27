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

/* ---- Βρόχοι του κλάδου A με το πολύ kA workers (επιλογή -overlap, overlap.c) ------------
 * Με -overlap ο κλάδος A (β, συμμετρικοποίηση, έλξη) τρέχει ταυτόχρονα με τον R (δέντρο,
 * walk). Οι φάσεις του A περιορίζονται από τη μνήμη και δεν επιταχύνονται μετά τα ~6-8
 * workers· με κανονικό cilk_for όμως το work stealing στέλνει σε αυτές όσους workers στέλνει
 * και στο walk (πρωτότυπο 26/11: coPapersDBLP μόνο -1%). Η capped_for περιορίζει τον βρόχο:
 *
 *   OV_CAP == 0 (χωρίς -overlap): cilk_for πάνω σε όλα τα κομμάτια, όπως πάντα.
 *   OV_CAP == kA: cilk_for πάνω σε kA «σκέλη». Μέσα σε ένα σκέλος η δουλειά είναι σειριακή,
 *     άρα στον βρόχο δουλεύουν το πολύ kA workers· οι άλλοι κλέβουν δουλειά του R. Τα σκέλη
 *     παίρνουν κομμάτια από κοινό μετρητή: όποιο τελειώνει ένα, παίρνει το επόμενο ελεύθερο
 *     (όπως το par_for των Pthreads). Ποιος worker τρέχει ποιο σκέλος το αποφασίζει το Cilk.
 *   Βοήθεια: όταν τελειώσει ο R, σηκώνει τη σημαία OV_R_DONE. Το σκέλος που τη βλέπει πρώτο
 *     παίρνει με μία ατομική πράξη (exchange) ό,τι κομμάτια έμειναν και τα κάνει κανονικό
 *     cilk_for, που το κλέβουν οι workers που έμειναν χωρίς δουλειά· τα άλλα σκέλη βρίσκουν τον
 *     μετρητή στο τέλος και σταματούν. Βρόχος που αρχίζει μετά το τέλος του R: κανονικό cilk_for.
 *     (Το αντίστροφο, όταν τελειώνει πρώτος ο A, το κάνει μόνο του το work stealing: οι workers
 *     του πάνε στα κομμάτια του walk.)
 *
 * Γιατί μετρητής και όχι σταθερό μοίρασμα στα σκέλη (27/11, results/timings/cilk_cap_*): μέσα στην
 * επικάλυψη τα σκέλη δεν προχωρούν με την ίδια ταχύτητα (μοιράζονται πυρήνες και μνήμη με το
 * walk), και με σταθερό μερίδιο το πιο αργό ορίζει το τέλος του A. Μετρήθηκαν: κυκλικά ανά κομμάτι,
 * μονάδες 4 / 8 κομματιών, 16 μονάδες ανά σκέλος, ένα μπλοκ ανά σκέλος, και ο μετρητής, στα
 * coPapersDBLP, k49, com-Amazon και σε συνθετικά με τις βαριές γραμμές μαζεμένες: ο μετρητής 0,9%
 * κατά μέσο όρο από τον καλύτερο (το πολύ 3,7%), οι άλλοι 3,2-3,9% (ως 6,5-9,9%)· τα μπλοκ και οι
 * 16 μονάδες έχαναν όλο το κέρδος όταν οι βαριές γραμμές ήταν μαζεμένες. Κόστος: μία ατομική
 * πράξη ανά κομμάτι (~20 ns σε ~10 μs).
 *
 * Η σημαία είναι μόνο σήμα για το «πόσοι δουλεύουν»: ο A δεν διαβάζει τίποτα από τον R, γι'
 * αυτό αρκεί relaxed. fn(c, ctx): η δουλειά του κομματιού c. */
#include <stdatomic.h>
extern int OV_CAP;                 /* 0, ή kA όσο τρέχει η overlap_run (overlap.c) */
extern atomic_int OV_R_DONE;       /* 1 όταν ο κλάδος R τελειώσει                  */

typedef void (*chunk_fn)(int64_t c, void *ctx);

/* ΠΕΙΡΑΜΑ (27/11, results/timings/cilk_cap_*): πώς μοιράζονται τα κομμάτια στα kA σκέλη.
 * TSNE_CAP_B: (κενό) ή 1 = κυκλικά ανά κομμάτι· <B> = μονάδες B διαδοχικών κομματιών, κυκλικά στα
 * σκέλη (το σκέλος s: οι μονάδες s, s+k, ...)· contig = ένα μπλοκ ανά σκέλος· units<U> = U μονάδες ανά
 * σκέλος· counter = κοινός μετρητής (κρατήθηκε· το επόμενο commit αφήνει μόνο αυτόν). */
static inline int64_t cap_unit(int64_t nc, int k) {
  const char *e = getenv("TSNE_CAP_B");
  if (!e) return 1;
  if (!strcmp(e, "contig")) return (nc + k - 1) / k;
  if (!strncmp(e, "units", 5)) {
    int64_t U = atoll(e + 5), B = (nc + (int64_t)k * U - 1) / ((int64_t)k * U);
    return B < 1 ? 1 : B;
  }
  int64_t B = atoll(e);
  return B < 1 ? 1 : B;
}

static inline void capped_for_counter(int64_t nc, chunk_fn fn, void *ctx, int k) {
  _Atomic int64_t next = 0;
  #pragma cilk grainsize 1
  cilk_for (int s = 0; s < k; s++) {
    int64_t c;
    while ((c = atomic_fetch_add_explicit(&next, 1, memory_order_relaxed)) < nc) {
      fn(c, ctx);
      if (atomic_load_explicit(&OV_R_DONE, memory_order_relaxed)) {
        int64_t c0 = atomic_exchange_explicit(&next, nc, memory_order_relaxed);
        if (c0 < nc) {
          #pragma cilk grainsize 1
          cilk_for (int64_t j = c0; j < nc; j++) fn(j, ctx);
        }
        break;
      }
    }
  }
}

static inline void capped_for(int64_t nc, chunk_fn fn, void *ctx) {
  const int k = OV_CAP;
  if (k <= 0 || nc <= k || atomic_load_explicit(&OV_R_DONE, memory_order_relaxed)) {
    #pragma cilk grainsize 1
    cilk_for (int64_t c = 0; c < nc; c++) fn(c, ctx);
    return;
  }
  const char *mode = getenv("TSNE_CAP_B");
  if (mode && !strcmp(mode, "counter")) { capped_for_counter(nc, fn, ctx, k); return; }
  const int64_t B = cap_unit(nc, k), nu = (nc + B - 1) / B;   /* μονάδες */
  #pragma cilk grainsize 1
  cilk_for (int s = 0; s < k; s++) {
    for (int64_t u = s; u < nu; u += k) {
      int64_t end = (u + 1) * B < nc ? (u + 1) * B : nc;
      for (int64_t c = u * B; c < end; c++) {
        if (atomic_load_explicit(&OV_R_DONE, memory_order_relaxed)) {
          /* ό,τι μένει: τα c .. end-1 αυτής της μονάδας, και οι μονάδες u+k, u+2k, ... */
          int64_t r0 = end - c, later = (nu - 1 - u) / k, left = r0 + later * B;
          #pragma cilk grainsize 1
          cilk_for (int64_t j = 0; j < left; j++) {
            int64_t q = j < r0 ? c + j : (u + k * (1 + (j - r0) / B)) * B + (j - r0) % B;
            if (q < nc) fn(q, ctx);
          }
          goto done;
        }
        fn(c, ctx);
      }
    }
  done:;
  }
}

#endif
