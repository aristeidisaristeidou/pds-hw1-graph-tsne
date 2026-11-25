/* check.c -- έλεγχοι των δεδομένων και των αποτελεσμάτων, και το ρολόι.
 * Σειριακά επίτηδες: τίποτα από αυτά δεν χρονομετρείται. */
#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* CLOCK_MONOTONIC: δεν πάει ποτέ πίσω, ακόμα κι αν αλλάξει η ώρα του συστήματος.
 * Μετρά πραγματικό χρόνο· ο χρόνος CPU θα άθροιζε όλα τα threads. */
double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Ένα αντίγραφο του ptr[0..n-1]: ο cursor[j] ξεκινά στην αρχή της γραμμής j και
 * προχωρά μέσα της (το ίδιο κόλπο με την prow_symmetrize, kernels.h). */
static int64_t *new_cursors(const csr_t *G) {
  int64_t *cursor = malloc((size_t)G->n * sizeof *cursor);
  if (!cursor) { fprintf(stderr, "out of memory\n"); exit(1); }
  memcpy(cursor, G->ptr, (size_t)G->n * sizeof *cursor);
  return cursor;
}

/* Τυπώνει τι είναι λάθος και πού, και σταματά το πρόγραμμα. */
static void bad_graph(const char *problem, int64_t i, int64_t k) {
  fprintf(stderr, "check_graph: %s at row %lld, entry %lld\n",
          problem, (long long)i, (long long)k);
  exit(1);
}

void check_graph(const csr_t *G) {
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      if (j < 0 || j >= G->n)                      bad_graph("index out of range", i, k);
      if (j == i)                                  bad_graph("diagonal entry", i, k);
      if (k > G->ptr[i] && G->idx[k - 1] >= j)     bad_graph("indices not sorted", i, k);
      if (!(G->val[k] > 0.0))                      bad_graph("weight not positive", i, k);
    }
  }
  /* Συμμετρία, χωρίς αναζήτηση: αν επισκεφτούμε τις γραμμές με τη σειρά, κάθε
   * στοιχείο (i, j) πρέπει να βρει το (j, i) ακριβώς εκεί που δείχνει ο μετρητής
   * της γραμμής j, και με το ίδιο βάρος. Αν όχι, ο W δεν είναι συμμετρικός. */
  int64_t *cursor = new_cursors(G);
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      int64_t j = G->idx[k];
      int64_t kt = cursor[j]++;
      if (kt >= G->ptr[j + 1] || G->idx[kt] != i || G->val[kt] != G->val[k])
        bad_graph("not symmetric", i, k);
    }
  }
  free(cursor);
}

/* Η μεγαλύτερη διαφορά, όχι ο μέσος όρος: ένα λάθος σε ένα μόνο σημείο φαίνεται. */
double max_abs_diff(const double *a, const double *b, int64_t len) {
  double m = 0.0;
  for (int64_t k = 0; k < len; k++) {
    double e = fabs(a[k] - b[k]);
    if (e > m) m = e;
  }
  return m;
}

/* Διαιρεί με τη μεγαλύτερη τιμή του ref και όχι στοιχείο προς στοιχείο: αλλιώς
 * σημεία με δύναμη σχεδόν 0 θα έδιναν τεράστια σχετικά σφάλματα χωρίς νόημα. */
double rel_max_err(const double *x, const double *ref, int64_t len) {
  double m = 0.0;
  for (int64_t k = 0; k < len; k++)
    if (fabs(ref[k]) > m) m = fabs(ref[k]);
  return max_abs_diff(x, ref, len) / m;
}

/* Δύο ιδιότητες που πρέπει να έχει ο P: άθροισμα 1 και συμμετρία. */
void check_P(const csr_t *G, const double *P, double *sum, double *asym) {
  double s = 0.0, a = 0.0;
  int64_t *cursor = new_cursors(G);
  for (int64_t i = 0; i < G->n; i++) {
    for (int64_t k = G->ptr[i]; k < G->ptr[i + 1]; k++) {
      s += P[k];
      int64_t kt = cursor[G->idx[k]]++;       /* το στοιχείο (j, i) */
      double e = fabs(P[k] - P[kt]);
      if (e > a) a = e;
    }
  }
  free(cursor);
  *sum = s;
  *asym = a;
}
