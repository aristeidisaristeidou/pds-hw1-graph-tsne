/* tree_fixed.c (σειριακό) -- φάσεις 3-4 με quadtree σταθερού βάθους.
 * Η διάταξη (quads) εξηγείται στο src/common/tsne.h, τα κοινά κομμάτια στο bh.h. */
#include "bh.h"
#include <stdio.h>
#include <stdlib.h>

/* Μνήμη ευθυγραμμισμένη στα 64 bytes (μία γραμμή cache): το θέλει η AVX2 για τα
 * κέντρα (_mm256_load_pd), και ένα quad των 128 bytes πιάνει ακριβώς 2 γραμμές.
 * Το μέγεθος στρογγυλεύεται προς τα πάνω, γιατί το απαιτεί η aligned_alloc. */
static void *xmalloc(size_t bytes) {
  void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!p) { fprintf(stderr, "tree_fixed: out of memory\n"); exit(1); }
  return p;
}

/* Το πρώτο quad του επιπέδου l. Πριν από αυτό υπάρχουν 1 + 4 + 16 + ... + 4^(l-1)
 * κελιά, δηλαδή (4^l - 1)/3. Το 4^l γράφεται ως μετατόπιση: 1 << 2l. */
static inline int64_t level_start(int l) { return (((int64_t)1 << (2 * l)) - 1) / 3; }

/* Φάση 3: counting sort των σημείων ανά φύλλο. Δεν συγκρίνουμε σημεία μεταξύ
 * τους: μετράμε πόσα πάνε σε κάθε φύλλο, υπολογίζουμε πού αρχίζει το καθένα, και
 * βάζουμε κάθε σημείο στη θέση του. Κόστος O(n + 4^L).
 * Το φύλλο c (ο αριθμός Morton του στο πλέγμα) είναι το παιδί c%4 του quad
 * level_start(L-1) + c/4, γιατί τέσσερα διαδοχικά φύλλα έχουν τον ίδιο γονιό. */
void ftree_build(ftree_t *T, const double *Y, int64_t n, int L, int m) {
  bhtree_t *B = &T->bh;
  int64_t nleaf = (int64_t)1 << (2 * L);
  if (!B->quad) {
    B->nquad = level_start(L);
    B->quad = xmalloc((size_t)B->nquad * sizeof *B->quad);
    B->xs = xmalloc((size_t)(n + 4) * sizeof *B->xs);
    B->ys = xmalloc((size_t)(n + 4) * sizeof *B->ys);
    B->perm = xmalloc((size_t)n * sizeof *B->perm);
    T->leaf_of = xmalloc((size_t)n * sizeof *T->leaf_of);
  }
  B->n = n; B->levels = L; B->root_leaf = (n <= m);
  T->L = L; T->m = m;
  bounding_square(Y, n, &B->x0, &B->y0, &B->side);

  bhquad_t *last = B->quad + level_start(L - 1);   /* τα quads που κρατούν τα φύλλα */
  int64_t gmax = ((int64_t)1 << L) - 1;
  double scale = (double)(gmax + 1) / B->side;

  /* 1. Το φύλλο κάθε σημείου, και πόσα σημεία παίρνει κάθε φύλλο. Κρατάμε το φύλλο
   *    στο leaf_of, για να μην ξαναϋπολογίσουμε το κλειδί στο βήμα 3. */
  for (int64_t g = 0; g < nleaf / 4; g++)
    for (int c = 0; c < 4; c++) last[g].count[c] = 0;
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = (uint32_t)morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->leaf_of[i] = c;
    last[c / 4].count[c % 4]++;
  }
  /* 2. Πού αρχίζουν τα σημεία κάθε φύλλου: το άθροισμα όσων προηγούνται (prefix
   *    sum). Τα φύλλα είναι σε σειρά Morton, άρα και τα σημεία. */
  int32_t pos = 0;
  for (int64_t c = 0; c < nleaf; c++) {
    last[c / 4].start[c % 4] = pos;
    pos += last[c / 4].count[c % 4];
  }
  /* 3. Κάθε σημείο στην επόμενη ελεύθερη θέση του φύλλου του. Χρησιμοποιούμε το
   *    ίδιο το start ως δείκτη, που προχωρά κατά ένα σε κάθε σημείο. */
  for (int64_t i = 0; i < n; i++) {
    uint32_t c = T->leaf_of[i];
    int32_t p = last[c / 4].start[c % 4]++;
    B->xs[p] = Y[2 * i];
    B->ys[p] = Y[2 * i + 1];
    B->perm[p] = (int32_t)i;
  }
  /* Στο τέλος κάθε start έχει προχωρήσει κατά count: το γυρίζουμε πίσω στην αρχή. */
  for (int64_t c = 0; c < nleaf; c++) last[c / 4].start[c % 4] -= last[c / 4].count[c % 4];
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;
}

/* Φάση 4: πρώτα τα φύλλα, από τα σημεία τους· μετά κάθε επίπεδο από τα παιδιά
 * του, από κάτω προς τα πάνω (το κέντρο ενός κελιού θέλει έτοιμα τα κέντρα των
 * παιδιών του). Το quad g κρατά τα παιδιά h = 4g+1+c του κελιού g, και τα παιδιά
 * του h βρίσκονται στο quad h: γι' αυτό δεν χρειάζονται δείκτες. */
void ftree_centers(ftree_t *T) {
  bhtree_t *B = &T->bh;
  int L = T->L, m = T->m;

  int64_t first = level_start(L - 1), count = (int64_t)1 << (2 * (L - 1));
  for (int64_t g = first; g < first + count; g++) {
    bhquad_t *Q = &B->quad[g];
    Q->level = L;
    for (int c = 0; c < 4; c++) {
      center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
      Q->next[c] = -1;                                   /* φύλλο */
    }
  }
  for (int l = L - 2; l >= 0; l--) {
    first = level_start(l); count = (int64_t)1 << (2 * l);
    for (int64_t g = first; g < first + count; g++) {
      bhquad_t *Q = &B->quad[g];
      Q->level = l + 1;
      for (int c = 0; c < 4; c++) {
        int64_t h = 4 * g + 1 + c;
        const bhquad_t *K = &B->quad[h];                   /* τα παιδιά του h */
        merge_children(K, &Q->count[c], &Q->cx[c], &Q->cy[c]);
        Q->start[c] = K->start[0];
        Q->next[c] = Q->count[c] > m ? (int32_t)h : -1;  /* ως m: απευθείας */
      }
    }
  }
}

void ftree_free(ftree_t *T) {
  free(T->bh.quad); free(T->bh.xs); free(T->bh.ys); free(T->bh.perm); free(T->leaf_of);
  *T = (ftree_t){0};
}
