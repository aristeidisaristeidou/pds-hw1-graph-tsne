/* crossover.c -- «κάτω από ποιο n κερδίζει το ακριβές» (εκφώνηση: «Below what n is the direct sum
 * faster?»). Για τα πρώτα n σημεία του Y0 (τα σημεία του k49 δεν είναι ταξινομημένα κατά κατηγορία:
 * τα πρώτα 1.000 έχουν 47 από τις 49), μετρά την άπωση με Barnes-Hut (κατασκευή + κέντρα + walk)
 * και ακριβώς, O(n^2), με τις συναρτήσεις της έκδοσης (τα object files της, χωρίς το main.o).
 *
 *   make crossover
 *   OMP_NUM_THREADS=15 ./build/crossover_openmp data/k49_norm_10NN     (CILK_NWORKERS, TSNE_THREADS)
 *
 * Κάθε μέθοδος τρέχει ξανά και ξανά για ~0,2 s (τουλάχιστον 3 φορές) μετά από μία προθέρμανση·
 * τυπώνεται ο διάμεσος. Γραμμή csv: n, BH ms, ακριβές ms, λόγος ακριβές / BH. */
#include "tsne.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double median(double *x, int k) {
  qsort(x, (size_t)k, sizeof *x, cmp);
  return k % 2 ? x[k / 2] : 0.5 * (x[k / 2 - 1] + x[k / 2]);
}

static double time_bh(const double *Y, int64_t n, double theta, double *F) {
  atree_t at = {0};
  double Z, t[4096];
  int k = 0;
  double start = now();
  atree_build(&at, Y, n, 16, 16); atree_centers(&at); bh_walk(&at.bh, theta, F, &Z);   /* προθέρμανση */
  do {
    double t0 = now();
    atree_build(&at, Y, n, 16, 16);
    atree_centers(&at);
    bh_walk(&at.bh, theta, F, &Z);
    t[k++] = now() - t0;
  } while (k < 4096 && (k < 3 || now() - start < 0.2));
  atree_free(&at);
  return median(t, k);
}

static double time_direct(const double *Y, int64_t n, double *F) {
  double Z, t[4096];
  int k = 0;
  double start = now();
  compute_repulsion_direct(Y, n, F, &Z);                                                /* προθέρμανση */
  do {
    double t0 = now();
    compute_repulsion_direct(Y, n, F, &Z);
    t[k++] = now() - t0;
  } while (k < 4096 && (k < 3 || now() - start < 0.2));
  return median(t, k);
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s data/<graph> [n ...]\n", argv[0]); return 1; }
  state_t S;
  if (read_state(argv[1], &S)) return 1;
  static const int64_t def[] = {250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000,
                                16000, 24000, 0};
  double *F = malloc(2 * (size_t)S.n * sizeof *F);
  printf("crossover,n,bh_ms,direct_ms,direct_over_bh\n");
  for (int a = 0;; a++) {
    int64_t n = argc > 2 ? (a + 2 < argc ? atoll(argv[a + 2]) : 0) : def[a];
    if (n == 0 && argc <= 2 && a > 0 && def[a] == 0) n = S.n;   /* στο τέλος και όλα τα σημεία */
    if (n <= 0 || n > S.n) break;
    double bh = time_bh(S.Y0, n, S.theta, F), dir = time_direct(S.Y0, n, F);
    printf("crossover,%lld,%.4f,%.4f,%.3f\n", (long long)n, 1e3 * bh, 1e3 * dir, dir / bh);
    fflush(stdout);
    if (n == S.n) break;
  }
  free(F);
  free(S.Y0);
  return 0;
}
