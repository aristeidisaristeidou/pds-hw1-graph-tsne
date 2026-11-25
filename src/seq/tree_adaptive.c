/* tree_adaptive.c (σειριακό) -- φάσεις 3-4 με adaptive quadtree.
 * Η διάταξη (quads) εξηγείται στο src/common/tsne.h, τα κοινά κομμάτια στο bh.h.
 *
 * Η ιδέα: ταξινομούμε τα σημεία κατά κλειδί Morton. Μετά, τα σημεία κάθε κελιού
 * είναι ένα συνεχόμενο κομμάτι, και το σπάσιμο ενός κελιού στα τέσσερα παιδιά
 * του είναι απλώς τρία σύνορα μέσα σε αυτό το κομμάτι. Κανένα σημείο δεν
 * ξαναμετακινείται όσο χτίζεται το δέντρο. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RADIX_BITS 11                 /* 11 bits ανά πέρασμα: τα 32 bits του κλειδιού */
#define RADIX      (1 << RADIX_BITS)  /* (D = 16) βγαίνουν σε 3 περάσματα            */

/* Μνήμη ευθυγραμμισμένη στα 64 bytes (βλ. το ίδιο στο tree_fixed.c). */
static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_adaptive: out of memory\n"); exit(1); }
  return p;
}

/* Ταξινόμηση των σημείων κατά κλειδί: radix sort, 11 bits («ψηφίο») τη φορά, από
 * τα χαμηλότερα προς τα υψηλότερα. Κάθε πέρασμα είναι ένα counting sort:
 * μετράμε πόσα κλειδιά έχουν κάθε ψηφίο, το prefix sum λέει πού αρχίζει κάθε
 * ψηφίο, και μοιράζουμε τα κλειδιά στις θέσεις τους.
 *
 * Γιατί δουλεύει από τα χαμηλά προς τα υψηλά: κάθε πέρασμα είναι «ευσταθές»,
 * δηλαδή όσα έχουν ίδιο ψηφίο κρατούν τη σειρά που είχαν. Έτσι το αποτέλεσμα των
 * προηγούμενων περασμάτων δεν χαλάει, απλώς γίνεται δευτερεύον κριτήριο.
 *
 * Τα κλειδιά πηγαινοέρχονται ανάμεσα σε δύο πίνακες. Επιστρέφει σε ποιον από
 * τους δύο (0 ή 1) κατέληξε το αποτέλεσμα. Μαζί με το κλειδί μετακινείται και ο
 * αριθμός του σημείου (ibuf), ώστε να ξέρουμε ποιο σημείο είναι. */
static int radix_sort(uint64_t *kbuf[2], int32_t *ibuf[2], int64_t n, int keybits) {
  int src = 0;
  for (int shift = 0; shift < keybits; shift += RADIX_BITS) {
    const uint64_t *k = kbuf[src];
    const int32_t *id = ibuf[src];
    uint64_t *k2 = kbuf[1 - src];
    int32_t *id2 = ibuf[1 - src];
    int64_t pos[RADIX];
    memset(pos, 0, sizeof pos);
    for (int64_t i = 0; i < n; i++) pos[(k[i] >> shift) & (RADIX - 1)]++;
    /* Από πλήθη σε αρχικές θέσεις (prefix sum). */
    int64_t sum = 0;
    for (int b = 0; b < RADIX; b++) { int64_t c = pos[b]; pos[b] = sum; sum += c; }
    for (int64_t i = 0; i < n; i++) {
      int64_t p = pos[(k[i] >> shift) & (RADIX - 1)]++;
      k2[p] = k[i];
      id2[p] = id[i];
    }
    src = 1 - src;
  }
  return src;
}

/* Η πρώτη θέση στο lo ... hi-1 όπου τα 2 bits στη θέση `shift` είναι >= q, δηλαδή
 * πού αρχίζει το παιδί q. Δυαδική αναζήτηση: τα κλειδιά του κελιού είναι
 * ταξινομημένα και συμφωνούν στα πιο πάνω bits, άρα αυτά τα 2 bits μόνο αυξάνουν. */
static int32_t first_with_digit(const uint64_t *key, int32_t lo, int32_t hi, int shift, uint64_t q) {
  while (lo < hi) {
    int32_t mid = lo + (hi - lo) / 2;
    if (((key[mid] >> shift) & 3) < q) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/* Ένα νέο quad στο τέλος του πίνακα: τα τέσσερα παιδιά του κελιού (επιπέδου
 * `level` - 1) που έχει τα σημεία lo ... lo+count-1. Τα χωρίζουν τα επόμενα δύο
 * bits του κλειδιού: 00, 01, 10, 11. */
static void new_quad(atree_t *T, int32_t lo, int32_t count, int level) {
  bhtree_t *B = &T->bh;
  /* Ο πίνακας γέμισε: διπλάσιος, με αντιγραφή. Δεν ξέρουμε από πριν πόσα quads
   * θα βγουν· με τον διπλασιασμό οι αντιγραφές είναι συνολικά λίγες. */
  if (B->nquad == T->capacity) {
    T->capacity *= 2;
    bhquad_t *q = xmalloc((size_t)T->capacity * sizeof *q);
    memcpy(q, B->quad, (size_t)B->nquad * sizeof *q);
    free(B->quad);
    B->quad = q;
  }
  bhquad_t *Q = &B->quad[B->nquad++];
  int shift = 2 * (T->D - level);
  int32_t cut[5];                       /* το παιδί c έχει τα σημεία cut[c] ... cut[c+1]-1 */
  cut[0] = lo; cut[4] = lo + count;
  for (int q = 1; q < 4; q++) cut[q] = first_with_digit(T->key, cut[q - 1], cut[4], shift, (uint64_t)q);
  Q->level = level;
  for (int c = 0; c < 4; c++) {
    Q->start[c] = cut[c];
    Q->count[c] = cut[c + 1] - cut[c];
  }
}

/* Φάση 3: ταξινόμηση των σημείων κατά το κλειδί τους στο βαθύτερο επίπεδο D, και
 * μετά τα quads επίπεδο προς επίπεδο. Δεν χρειάζεται ξεχωριστή ουρά: ο ίδιος ο
 * πίνακας των quads είναι η ουρά (διαβάζουμε από την αρχή, προσθέτουμε στο τέλος). */
void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D) {
  bhtree_t *B = &T->bh;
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
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  /* 1. Κλειδιά, ταξινόμηση, και τα σημεία αντιγραμμένα στη νέα σειρά. Η αντιγραφή
   *    αξίζει: το walk διαβάζει τα σημεία ενός φύλλου συνεχόμενα. */
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int which = radix_sort(T->kbuf, T->ibuf, n, 2 * D);
  T->key = T->kbuf[which];
  B->perm = T->ibuf[which];
  for (int64_t p = 0; p < n; p++) {
    int64_t i = B->perm[p];
    B->xs[p] = Y[2 * i];
    B->ys[p] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  /* 2. Τα quads. Ένα παιδί με πάνω από m σημεία, που δεν έφτασε στο επίπεδο D,
   *    αποκτά δικό του quad στο τέλος του πίνακα. Το nquad μεγαλώνει όσο τρέχει
   *    ο βρόχος· σταματά όταν κανένα παιδί δεν θέλει άλλο σπάσιμο. */
  B->nquad = 0;
  if (B->root_leaf) return;
  new_quad(T, 0, (int32_t)n, 1);
  for (int64_t k = 0; k < B->nquad; k++) {
    for (int c = 0; c < 4; c++) {
      bhquad_t *Q = &B->quad[k];               /* κάθε φορά από την αρχή: η new_quad μπορεί
                                                * να μετέφερε τον πίνακα αλλού στη μνήμη */
      if (Q->count[c] > m && Q->level < D) {
        Q->next[c] = (int32_t)B->nquad;
        new_quad(T, Q->start[c], Q->count[c], Q->level + 1);
      } else {
        Q->next[c] = -1;
      }
    }
  }
}

/* Φάση 4: τα παιδιά ενός quad βρίσκονται πάντα μετά από αυτό. Άρα, αν πάμε από το
 * τέλος προς την αρχή, κάθε quad βρίσκει έτοιμα τα κέντρα των παιδιών του, χωρίς
 * αναδρομή. Φύλλο (next < 0): από τα σημεία του. Αλλιώς: από τα παιδιά του. */
void atree_centers(atree_t *T) {
  bhtree_t *B = &T->bh;
  for (int64_t k = B->nquad - 1; k >= 0; k--) {
    bhquad_t *Q = &B->quad[k];
    for (int c = 0; c < 4; c++) {
      if (Q->next[c] < 0) {
        center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
      } else {
        int32_t cnt;                     /* δεν χρειάζεται: το πλήθος είναι ήδη γνωστό */
        merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]);
      }
    }
  }
}

void atree_free(atree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys);
  for (int b = 0; b < 2; b++) { free(T->kbuf[b]); free(T->ibuf[b]); }
  *T = (atree_t){0};
}
