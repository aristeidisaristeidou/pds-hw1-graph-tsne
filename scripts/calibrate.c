/* calibrate.c -- τι μπορεί να κάνει αυτό το μηχάνημα ανά αριθμό threads. Είναι τα
 * «ταβάνια»: μια φάση που περιορίζεται από τη μνήμη δεν μπορεί να κλιμακώσει
 * περισσότερο από το εύρος ζώνης, όσα threads κι αν της δώσουμε.
 *
 *   make calibrate && ./build/calibrate [MB]     (πίνακας MB megabytes, προεπιλογή 512)
 *
 *   read      άθροισμα ενός πίνακα που δεν χωράει σε καμία cache     (GB/s)
 *   write     γέμισμά του με κανονικές εγγραφές: ο επεξεργαστής διαβάζει πρώτα
 *             κάθε γραμμή cache από τη μνήμη και μετά τη γράφει       (GB/s γραμμένα)
 *   write NT  γέμισμά του με non-temporal εγγραφές: κατευθείαν στη μνήμη, χωρίς
 *             την ανάγνωση                                          (GB/s γραμμένα)
 *   compute   οι πράξεις του walk, (1 + d^2)^-1 και η δύναμη, σε δεδομένα που
 *             μένουν σε καταχωρητές: καθόλου μνήμη       (G αλληλεπιδράσεις/s)
 *
 * Διάμεσος 9 εκτελέσεων μετά από προθέρμανση, p = 1 2 4 8 16 (static μπλοκ).
 */
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* Τα αποτελέσματα μαζεύονται εδώ και «χρησιμοποιούνται» στο τέλος: αλλιώς ο compiler
 * θα καταλάβαινε ότι δεν χρειάζονται και θα έσβηνε τους βρόχους. */
static double sink;

static void bench_read(const double *a, size_t len) {
  double s = 0.0;
  #pragma omp parallel for schedule(static) reduction(+:s)
  for (size_t k = 0; k < len; k++) s += a[k];
  sink += s;
}
static void bench_write(double *a, size_t len) {
  #pragma omp parallel for schedule(static)
  for (size_t k = 0; k < len; k++) a[k] = (double)k;
}
static void bench_write_nt(double *a, size_t len) {
  #pragma omp parallel
  {
    #pragma omp for schedule(static) nowait
    for (size_t k = 0; k < len; k += 4)           /* a ευθυγραμμισμένο στα 64 bytes, len % 4 == 0 */
      _mm256_stream_pd(a + k, _mm256_set_pd((double)(k + 3), (double)(k + 2), (double)(k + 1), (double)k));
    _mm_sfence();   /* οι non-temporal εγγραφές αυτού του thread έφτασαν στη μνήμη */
  }
}
/* Κάθε thread: `per` αλληλεπιδράσεις όπως στο walk, 4 λωρίδες x 4 αλυσίδες. Κάθε
 * βήμα μιας αλυσίδας χρειάζεται το προηγούμενο, οπότε μετράμε κυρίως τον χρόνο
 * αναμονής των διαιρέσεων· γι' αυτό βοηθά και το SMT (16 threads σε 8 πυρήνες). */
static void bench_compute(long per) {
  double s = 0.0;
  #pragma omp parallel reduction(+:s)
  {
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d x[4], f[4];
    for (int c = 0; c < 4; c++) {
      x[c] = _mm256_set_pd(0.1 * c, 0.2, 0.3, 0.4 + omp_get_thread_num());
      f[c] = _mm256_setzero_pd();
    }
    for (long r = 0; r < per / 16; r++)
      for (int c = 0; c < 4; c++) {
        __m256d d2 = _mm256_mul_pd(x[c], x[c]);
        __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));
        f[c] = _mm256_add_pd(f[c], _mm256_mul_pd(_mm256_mul_pd(q, q), x[c]));
        x[c] = _mm256_add_pd(x[c], q);              /* η επόμενη είσοδος εξαρτάται από αυτήν */
      }
    double t[4];
    for (int c = 0; c < 4; c++) {
      _mm256_storeu_pd(t, f[c]);
      s += t[0] + t[1] + t[2] + t[3];
    }
  }
  sink += s;
}

int main(int argc, char **argv) {
  size_t mb = argc > 1 ? (size_t)atol(argv[1]) : 512;
  size_t len = mb * (1u << 20) / sizeof(double) / 4 * 4;
  double *a = aligned_alloc(64, len * sizeof *a);
  if (!a) { fprintf(stderr, "out of memory\n"); return 1; }
  memset(a, 0, len * sizeof *a);
  const long per = 100000000;                        /* αλληλεπιδράσεις ανά thread */
  static const int PS[] = {1, 2, 4, 8, 16};
  printf("array %zu MB; median of 9\n", mb);
  printf("threads |  read GB/s | write GB/s | write NT GB/s | compute G/s (x of p=1)\n");
  double base = 0.0;
  for (int q = 0; q < 5; q++) {
    int p = PS[q];
    omp_set_num_threads(p);
    double t[4][9];
    for (int r = -1; r < 9; r++) {                  /* r = -1: προθέρμανση */
      double t0 = now(); bench_read(a, len);      double t1 = now();
      bench_write(a, len);                        double t2 = now();
      bench_write_nt(a, len);                     double t3 = now();
      bench_compute(per);                         double t4 = now();
      if (r >= 0) { t[0][r] = t1 - t0; t[1][r] = t2 - t1; t[2][r] = t3 - t2; t[3][r] = t4 - t3; }
    }
    for (int v = 0; v < 4; v++) qsort(t[v], 9, sizeof(double), cmpd);
    double gb = (double)(len * sizeof *a) / 1e9;
    double comp = (double)per * p / t[3][4] / 1e9;
    if (p == 1) base = comp;
    printf("  %2d    | %10.1f | %10.1f | %13.1f | %8.2f (%.2f)\n", p, gb / t[0][4], gb / t[1][4],
           gb / t[2][4], comp, comp / base);
  }
  return sink == 12345.0;
}
