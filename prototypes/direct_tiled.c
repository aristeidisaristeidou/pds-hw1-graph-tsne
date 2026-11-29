/* direct_tiled.c -- πρωτότυπο (27/11, το (α) της λίστας): γιατί το ακριβές O(n^2) κλιμακώνει λίγο, και
 * αν το tiling βοηθά. Εκτός repo· χτίζεται με τα object files του σειριακού (μόνο για το διάβασμα).
 *
 *   gcc -Isrc/common -Istarter $(pkg-config --cflags matio) -std=gnu11 -O3 -march=native \
 *       -ffp-contract=fast -fopenmp -o ../prototypes/direct_tiled ../prototypes/direct_tiled.c \
 *       <τα .o του build/seq εκτός από το main.o> $(pkg-config --libs matio) -lm
 *   OMP_NUM_THREADS=15 ../prototypes/direct_tiled data/k49_norm_10NN [n]      (από τη ρίζα του repo)
 *
 * Σήμερα (src/openmp/direct.c): κάθε γραμμή i περνά όλα τα k > i, διαβάζει x[k], y[k] και ξαναγράφει
 * gx[k], gy[k] (πίνακες του thread): 32 bytes ανά k. Όταν n * 32 bytes δεν χωράνε στην L2 (512 KB:
 * n > ~16.000), κάθε γραμμή τα φέρνει ξανά από την L3· στα 15 threads το speedup πέφτει από 5,5 (n =
 * 8.000) σε 3,2-5 (k49, n = 38.547), results/timings/crossover_2026-11-27.csv.
 * Tiling: μπλοκ R = 64 γραμμών (όπως τα κομμάτια σήμερα)· τα k σε κομμάτια των C σημείων· για κάθε
 * κομμάτι, όλες οι R γραμμές πάνω του (32 C bytes: C = 512 -> 16 KB, μένει στην L1). Ίδιες πράξεις,
 * άλλη σειρά προσθέσεων (Frep, Z αλλάζουν στο τελευταίο ψηφίο). */
#include "tsne.h"
#include "bh.h"
#include "data.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Τα ζεύγη (i, k), k στο [k0, k1), k > i: όπως η direct_pairs_row (bh.h), σε ένα κομμάτι των k. */
static inline bh_sum_t pairs_range(int64_t i, int64_t k0, int64_t k1, const double *x, const double *y,
                                   double *gx, double *gy) {
  double xi = x[i], yi = y[i], fx = 0.0, fy = 0.0, z = 0.0;
  #pragma omp simd reduction(+:fx, fy, z)
  for (int64_t k = k0; k < k1; k++) {
    double dx = xi - x[k], dy = yi - y[k];
    double q = 1.0 / (1.0 + dx * dx + dy * dy);
    double ax = q * q * dx, ay = q * q * dy;
    z += q;
    fx += ax; fy += ay;
    gx[k] -= ax; gy[k] -= ay;
  }
  return (bh_sum_t){fx, fy, z};
}

#define R 64
/* C = 0: ο σημερινός τρόπος (γραμμή-γραμμή). */
static double direct(const double *x, const double *y, int64_t n, double *g, int p, int64_t C, double *F) {
  memset(g, 0, (size_t)p * 2 * (size_t)n * sizeof *g);
  double zsum = 0.0;
  #pragma omp parallel num_threads(p) reduction(+:zsum)
  {
    double *gx = g + (size_t)omp_get_thread_num() * 2 * (size_t)n, *gy = gx + n;
    #pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < (n + R - 1) / R; b++) {
      int64_t lo = b * R, hi = lo + R < n ? lo + R : n;
      if (C == 0) {
        for (int64_t i = lo; i < hi; i++) {
          bh_sum_t s = direct_pairs_row(i, x, y, n, gx, gy);
          gx[i] += s.fx; gy[i] += s.fy; zsum += s.z;
        }
      } else {
        double fx[R] = {0}, fy[R] = {0};
        for (int64_t k0 = lo + 1; k0 < n; k0 += C) {
          int64_t k1 = k0 + C < n ? k0 + C : n;
          for (int64_t i = lo; i < hi; i++) {
            int64_t ks = i + 1 > k0 ? i + 1 : k0;
            if (ks >= k1) continue;
            bh_sum_t s = pairs_range(i, ks, k1, x, y, gx, gy);
            fx[i - lo] += s.fx; fy[i - lo] += s.fy; zsum += s.z;
          }
        }
        for (int64_t i = lo; i < hi; i++) { gx[i] += fx[i - lo]; gy[i] += fy[i - lo]; }
      }
    }
  }
  zsum *= 2.0;
  #pragma omp parallel for num_threads(p) schedule(static)
  for (int64_t i = 0; i < n; i++) {
    double fx = 0.0, fy = 0.0;
    for (int t = 0; t < p; t++) { fx += g[(size_t)t * 2 * n + i]; fy += g[(size_t)t * 2 * n + n + i]; }
    F[2 * i] = fx / zsum; F[2 * i + 1] = fy / zsum;
  }
  return zsum;
}

int main(int argc, char **argv) {
  state_t S;
  if (argc < 2 || read_state(argv[1], &S)) return 1;
  int64_t n = argc > 2 ? atoll(argv[2]) : S.n;
  int p = omp_get_max_threads();
  double *x = malloc(n * 8), *y = malloc(n * 8), *g = malloc((size_t)p * 2 * n * 8);
  double *F0 = malloc(2 * n * 8), *F = malloc(2 * n * 8);
  for (int64_t i = 0; i < n; i++) { x[i] = S.Y0[2 * i]; y[i] = S.Y0[2 * i + 1]; }
  int64_t Cs[] = {0, 256, 512, 1024, 2048};
  double Z0 = 0;
  for (int c = 0; c < 5; c++) {
    double t[15], Z = 0;
    direct(x, y, n, g, p, Cs[c], c ? F : F0);                 /* προθέρμανση */
    for (int r = 0; r < 15; r++) {
      double t0 = now();
      Z = direct(x, y, n, g, p, Cs[c], c ? F : F0);
      t[r] = now() - t0;
    }
    qsort(t, 15, sizeof *t, cmpd);
    if (c == 0) Z0 = Z;
    double err = 0, mx = 0;
    for (int64_t i = 0; i < 2 * n; i++) {
      double d = fabs((c ? F[i] : F0[i]) - F0[i]);
      if (d > err) err = d;
      if (fabs(F0[i]) > mx) mx = fabs(F0[i]);
    }
    printf("tiled,%d,%lld,%lld,%.3f,%.2e,%.2e\n", p, (long long)n, (long long)Cs[c], 1e3 * t[7], err / mx,
           fabs(Z - Z0) / Z0);
  }
  return 0;
}
