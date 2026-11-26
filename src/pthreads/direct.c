/* direct.c (Pthreads) -- η ακριβής άπωση, O(n^2). Βλ. src/common/tsne.h.
 *
 * Όπως στο OpenMP (src/openmp/direct.c): κάθε ζεύγος μία φορά, και κάθε thread έχει ΔΙΚΟΥΣ
 * ΤΟΥ πίνακες δυνάμεων (η γραμμή i γράφει και σε κάθε k > i), που στο τέλος προστίθενται.
 * Οι γραμμές μικραίνουν (n-i-1 ζεύγη), γι' αυτό κομμάτια των 64 από τον κοινό μετρητή. */
#include "bh.h"
#include "pool.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct { team_t *T; const double *x, *y; int64_t n; double *g; } pairs_t;

static void xy_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  void **a = c;
  const double *Y = a[0];
  double *x = a[1], *y = a[2];
  for (int64_t i = lo; i < hi; i++) { x[i] = Y[2 * i]; y[i] = Y[2 * i + 1]; }
}

static void pairs_chunk(int64_t lo, int64_t hi, int t, void *c) {
  pairs_t *a = c;
  double *gx = a->g + (size_t)t * 2 * (size_t)a->n, *gy = gx + a->n;
  double *slot = team_slot(a->T, t);
  double z = slot[0];
  for (int64_t i = lo; i < hi; i++) {
    bh_sum_t s = direct_pairs_row(i, a->x, a->y, a->n, gx, gy);
    gx[i] += s.fx;
    gy[i] += s.fy;
    z += s.z;
  }
  slot[0] = z;
}

typedef struct { const double *g; int64_t n; int p; double zsum, *Frep; } sum_t;

static void sum_chunk(int64_t lo, int64_t hi, int t, void *c) {
  (void)t;
  sum_t *a = c;
  for (int64_t i = lo; i < hi; i++) {
    double fx = 0.0, fy = 0.0;           /* το σημείο i: άθροισμα στους πίνακες όλων */
    for (int u = 0; u < a->p; u++) {
      fx += a->g[(size_t)u * 2 * a->n + i];
      fy += a->g[(size_t)u * 2 * a->n + a->n + i];
    }
    a->Frep[2 * i] = fx / a->zsum;
    a->Frep[2 * i + 1] = fy / a->zsum;
  }
}

void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z) {
  team_t *T = team_current();
  PROF_PHASE(T, PH_DIRECT);
  int p = team_size(T);
  double *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
  double *g = calloc((size_t)p * 2 * (size_t)n, sizeof *g);   /* thread t: gx, μετά gy */
  if (!x || !y || !g) { fprintf(stderr, "direct: out of memory\n"); exit(1); }
  void *xy[3] = {(void *)Y, x, y};
  par_static(T, n, xy_chunk, xy);

  for (int t = 0; t < p; t++) team_slot(T, t)[0] = 0.0;
  pairs_t a = {T, x, y, n, g};
  par_for(T, n, 64, pairs_chunk, &a, 0);
  double zsum = 0.0;
  for (int t = 0; t < p; t++) zsum += team_slot(T, t)[0];
  zsum *= 2.0;                          /* κάθε ζεύγος μετρά και προς τις δύο μεριές */

  sum_t s = {g, n, p, zsum, Frep};
  par_static(T, n, sum_chunk, &s);
  *Z = zsum;
  free(x); free(y); free(g);
}
