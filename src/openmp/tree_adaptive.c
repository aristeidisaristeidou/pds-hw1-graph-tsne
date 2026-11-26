/* tree_adaptive.c (OpenMP) -- φάσεις 3-4 με το adaptive quadtree.
 * Βγάζει ακριβώς το ίδιο δέντρο με τη σειριακή έκδοση (src/seq/tree_adaptive.c,
 * εκεί εξηγείται η ιδέα), χτισμένο παράλληλα. Η διάταξη των quads: tsne.h.
 *
 * Κατασκευή: 1. το τετράγωνο των σημείων (reduction με min/max)
 *            2. τα κλειδιά Morton, κάθε σημείο μόνο του
 *            3. radix sort: κάθε thread μετρά το δικό του μπλοκ κλειδιών σε δικό
 *               του ιστόγραμμα, και μετά μετακινεί το μπλοκ του
 *            4. τα σημεία στη νέα σειρά
 *            5. τα quads, επίπεδο προς επίπεδο
 * Κέντρα:    επίπεδο προς επίπεδο από κάτω, όλα τα quads ενός επιπέδου μαζί
 */
#include "bh.h"
#include "radix.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11
#define RADIX      (1 << RADIX_BITS)
#define PAR_MIN    256      /* επίπεδο με λιγότερα quads: το κάνει ένα thread, γιατί το
                             * άνοιγμα παράλληλου τμήματος θα κόστιζε πιο πολύ */

/* Οι βρόχοι πάνω στα quads ενός επιπέδου (κατασκευή και κέντρα) μοιράζονται δυναμικά, σε
 * κομμάτια των QUAD_CHUNK quads. Γιατί όχι static: όταν πιάνουμε όλους τους λογικούς πυρήνες
 * (16), το λειτουργικό διακόπτει πού και πού ένα thread· με static, τα quads εκείνου τα
 * περιμένουν όλοι στο τέλος του βρόχου, με dynamic τα παίρνουν οι άλλοι. Μετρημένο (26/11,
 * 5 γύροι): ίδιο στα 8 threads, καλύτερο σε 4 από 6 περιπτώσεις στα 15-16 (coPapersDBLP στα
 * 16: 15,6 -> 11,6 ms). Το ίδιο στο radix sort ΔΕΝ βοήθησε σταθερά (μόνο p μπλοκ), οπότε εκεί
 * μένει «ένα μπλοκ ανά thread». */
#define QUAD_CHUNK 32

/* Μνήμη ευθυγραμμισμένη στα 64 bytes (βλ. src/seq/tree_fixed.c). */
static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

/* Όπως η bounding_square του bh.h: κάθε thread βρίσκει τα min/max του κομματιού του
 * και το reduction κρατά το μικρότερο και το μεγαλύτερο από όλα. */
static void par_bounding_square(const double *Y, int64_t n, double *x0, double *y0, double *side) {
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  #pragma omp parallel for schedule(static) reduction(min:xmin, ymin) reduction(max:xmax, ymax)
  for (int64_t i = 0; i < n; i++) {
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double s = fmax(xmax - xmin, ymax - ymin);
  *x0 = xmin; *y0 = ymin;
  *side = s > 0.0 ? s : 1.0;
}

/* Παράλληλο radix sort, 11 bits ανά πέρασμα (η σειριακή ιδέα: src/seq). Όλα τα
 * περάσματα σε ένα παράλληλο τμήμα, για να μην ανοίγει και κλείνει κάθε φορά.
 *
 * Το thread t έχει τα κλειδιά lo ... hi-1 και το δικό του ιστόγραμμα hist[t].
 * Σε κάθε πέρασμα:
 *   α. κάθε thread μετρά τα δικά του κλειδιά ανά ψηφίο·
 *   β. τα ιστογράμματα γίνονται αρχικές θέσεις. Η σειρά είναι το ουσιώδες: για κάθε
 *      ψηφίο, πρώτα τα κλειδιά του thread 0, μετά του 1, κ.ο.κ. Έτσι κάθε thread έχει
 *      δικές του θέσεις για κάθε ψηφίο (κανείς δεν γράφει πάνω σε άλλον), και η
 *      ταξινόμηση μένει ευσταθής, άρα ίδια με τη σειριακή όσα threads κι αν έχουμε.
 *      Γίνεται παράλληλα, κάθε thread για ένα κομμάτι των ψηφίων, σε δύο βήματα με
 *      φράγμα ανάμεσα (radix.h). Πριν το έκανε ένα thread μόνο του (omp single): στα
 *      Pthreads μετρήθηκε ~0,55 ms ανά εκτέλεση στο k49 με 15-16 threads·
 *   γ. κάθε thread μετακινεί τα κλειδιά του, χωρίς να ρωτά κανέναν.
 * Επιστρέφει ποιος από τους δύο πίνακες έχει το αποτέλεσμα. */
static int radix_sort(atree_t *T, int64_t n, int keybits) {
  int passes = (keybits + RADIX_BITS - 1) / RADIX_BITS;
  #pragma omp parallel
  {
    int t = omp_get_thread_num(), p = omp_get_num_threads();
    int64_t lo = n * t / p, hi = n * (t + 1) / p;
    int64_t *h = T->hist + (size_t)t * RADIX;
    for (int pass = 0; pass < passes; pass++) {
      int shift = pass * RADIX_BITS, src = pass & 1;
      const uint64_t *k = T->kbuf[src];
      const int32_t *id = T->ibuf[src];
      uint64_t *k2 = T->kbuf[1 - src];
      int32_t *id2 = T->ibuf[1 - src];
      memset(h, 0, RADIX * sizeof *h);
      for (int64_t i = lo; i < hi; i++) h[(k[i] >> shift) & (RADIX - 1)]++;
      #pragma omp barrier                     /* όλα τα ιστογράμματα έτοιμα */
      int64_t *tot = T->hist + (size_t)p * RADIX;   /* ανά ψηφίο (radix.h) */
      int64_t *rs = tot + RADIX;                    /* ανά thread: κλειδιά στο κομμάτι του */
      int d0 = RADIX * t / p, d1 = RADIX * (t + 1) / p;
      rs[t] = radix_digit_totals(T->hist, p, RADIX, d0, d1, tot);
      #pragma omp barrier                     /* όλα τα σύνολα έτοιμα */
      int64_t base = 0;
      for (int u = 0; u < t; u++) base += rs[u];
      radix_digit_offsets(T->hist, p, RADIX, d0, d1, base, tot);
      #pragma omp barrier                     /* οι αρχικές θέσεις έτοιμες */
      for (int64_t i = lo; i < hi; i++) {
        int64_t q = h[(k[i] >> shift) & (RADIX - 1)]++;
        k2[q] = k[i];
        id2[q] = id[i];
      }
      #pragma omp barrier                     /* το επόμενο πέρασμα διαβάζει τον k2 */
    }
  }
  return passes & 1;
}

/* Η πρώτη θέση στο lo ... hi-1 όπου τα 2 bits στη θέση `shift` είναι >= q: πού
 * αρχίζει το παιδί q (δυαδική αναζήτηση, τα κλειδιά είναι ταξινομημένα). */
static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Γεμίζει το quad `at`: τα τέσσερα παιδιά του κελιού (επιπέδου `level` - 1) με τα
 * σημεία lo ... lo+count-1, χωρισμένα από τα επόμενα δύο bits του κλειδιού.
 * Η θέση `at` δίνεται απ' έξω (στο σειριακό είναι «το τέλος του πίνακα»), ώστε
 * πολλά threads να γεμίζουν διαφορετικά quads ταυτόχρονα. */
static void fill_quad(atree_t *T, int64_t at, int32_t lo, int32_t count, int level) {
  bhquad_t *Q = &T->bh.quad[at];
  int shift = 2 * (T->D - level);
  int32_t cut[5];
  cut[0] = lo; cut[4] = lo + count;
  for (int q = 1; q < 4; q++) cut[q] = first_with_digit(T->key, cut[q - 1], cut[4], shift, (uint64_t)q);
  Q->level = level;
  for (int c = 0; c < 4; c++) {
    Q->start[c] = cut[c];
    Q->count[c] = cut[c + 1] - cut[c];
  }
}

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
  int p = omp_get_max_threads();
  if (!B->xs) {
    B->xs = xmalloc((size_t)(n + 4) * sizeof *B->xs);
    B->ys = xmalloc((size_t)(n + 4) * sizeof *B->ys);
    for (int b = 0; b < 2; b++) {
      T->kbuf[b] = xmalloc((size_t)n * sizeof *T->kbuf[b]);
      T->ibuf[b] = xmalloc((size_t)n * sizeof *T->ibuf[b]);
    }
    T->capacity = 1024;
    B->quad = xmalloc((size_t)T->capacity * sizeof *B->quad);
  }
  /* Ένα ιστόγραμμα ανά thread, 16 KB το καθένα (πολλαπλάσιο των 64 bytes, σε
   * ευθυγραμμισμένη μνήμη): δύο threads δεν γράφουν ποτέ στην ίδια γραμμή cache,
   * δηλαδή δεν υπάρχει false sharing. */
  if (T->hist_threads < p) {
    free(T->hist);
    T->hist = xmalloc((size_t)(p + 2) * RADIX * sizeof *T->hist);   /* +2: radix.h */
    T->hist_threads = p;
  }
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Κλειδιά, ταξινόμηση, και τα σημεία στη νέα σειρά. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T, n, 2 * D);
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) {
    int64_t i = B->perm[q];
    B->xs[q] = Y[2 * i];
    B->ys[q] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. Τα quads, ένα επίπεδο τη φορά: το επίπεδο είναι τα quads lo ... hi-1.
   *
   * Στο σειριακό κάθε νέο quad μπαίνει «στο τέλος του πίνακα». Με πολλά threads
   * αυτό θα ήταν ένας κοινός μετρητής, και η σειρά θα άλλαζε κάθε φορά. Αντί γι'
   * αυτό, τρία βήματα ανά επίπεδο:
   *   α. κάθε quad μετρά πόσα από τα παιδιά του θα σπάσουν (παράλληλα)·
   *   β. prefix sum: πού αρχίζουν τα νέα quads του καθενός (σειριακά, φθηνό)·
   *   γ. όλα γεμίζουν τα νέα τους quads, σε γνωστές και ξένες μεταξύ τους θέσεις
   *      (παράλληλα).
   * Το αποτέλεσμα είναι ακριβώς ο πίνακας του σειριακού. */
  B->nquad = 0;
  T->nlev = 0;
  if (B->root_leaf) return;
  fill_quad(T, 0, 0, (int32_t)n, 1);
  int64_t lo = 0, hi = 1;
  T->lev[0] = 0;
  while (lo < hi) {
    int64_t len = hi - lo;
    if (len > T->split_cap) {
      free(T->split);
      T->split_cap = 2 * len;
      T->split = xmalloc((size_t)T->split_cap * sizeof *T->split);
    }
    /* α. Πόσα παιδιά κάθε quad αποκτούν δικό τους quad. */
    #pragma omp parallel for schedule(dynamic, QUAD_CHUNK) if (len >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      const bhquad_t *Q = &B->quad[k];
      int s = 0;
      for (int c = 0; c < 4; c++) s += (Q->count[c] > m && Q->level < D);
      T->split[k - lo] = s;
    }
    /* β. Πού πάνε: μετά το τέλος του επιπέδου, με τη σειρά των γονιών τους. */
    int64_t total = 0;
    for (int64_t k = 0; k < len; k++) {
      int32_t v = T->split[k];
      T->split[k] = (int32_t)total;
      total += v;
    }
    /* Ξέρουμε πλέον πόσα νέα quads έρχονται: μεγαλώνουμε τον πίνακα ΤΩΡΑ, πριν
     * γράψουν τα threads, γιατί μετά δεν επιτρέπεται να μετακινηθεί. */
    if (hi + total > T->capacity) {
      while (hi + total > T->capacity) T->capacity *= 2;
      bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
      memcpy(q, B->quad, (size_t)hi * sizeof *q);
      free(B->quad);
      B->quad = q;
    }
    /* γ. Τα νέα quads. */
    #pragma omp parallel for schedule(dynamic, QUAD_CHUNK) if (len >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      int64_t j = hi + T->split[k - lo];
      for (int c = 0; c < 4; c++) {
        if (Q->count[c] > m && Q->level < D) {
          Q->next[c] = (int32_t)j;
          fill_quad(T, j, Q->start[c], Q->count[c], Q->level + 1);
          j++;
        } else {
          Q->next[c] = -1;
        }
      }
    }
    lo = hi;
    hi += total;
    T->lev[++T->nlev] = lo;           /* τα σύνορα των επιπέδων, για τα κέντρα */
  }
  B->nquad = hi;                     /* ισχύει T->lev[T->nlev] == nquad */
}

/* Φάση 4: ένα επίπεδο χρειάζεται έτοιμο το από κάτω του, οπότε τα επίπεδα γίνονται
 * το ένα μετά το άλλο, από κάτω προς τα πάνω. Μέσα σε ένα επίπεδο τα quads είναι
 * ανεξάρτητα. Ο σειριακός βρόχος «από το τέλος προς την αρχή» δεν κόβεται σε
 * κομμάτια όπως είναι, γι' αυτό κρατήσαμε τα σύνορα των επιπέδων (lev). */
void atree_centers(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int l = T->nlev - 1; l >= 0; l--) {
    int64_t lo = T->lev[l], hi = T->lev[l + 1];
    #pragma omp parallel for schedule(dynamic, QUAD_CHUNK) if (hi - lo >= PAR_MIN)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      for (int c = 0; c < 4; c++) {
        if (Q->next[c] < 0) {
          center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
        } else {
          int32_t cnt;                   /* δεν χρειάζεται: το πλήθος είναι ήδη γνωστό */
          merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]);
        }
      }
    }
  }
}

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  free(T->hist); free(T->split);
  *T = (atree_t){0};
}
