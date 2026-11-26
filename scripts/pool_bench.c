/* pool_bench.c -- σημείο 1 του σχεδίου των Pthreads: πόσο κοστίζει ένα ΑΔΕΙΟ παράλληλο τμήμα.
 *
 *   make pool_bench && TSNE_THREADS=16 ./build/pool_bench
 *
 * Τρεις μετρήσεις, σε μs ανά φορά (διάμεσος 7 ομάδων):
 *   team_run      μια άδεια δουλειά στη δεξαμενή (src/pthreads/pool.c): ο αρχηγός τη δίνει,
 *                 όλα τα μέλη τη «τρέχουν», ο αρχηγός περιμένει να τελειώσουν
 *   barrier       ένα team_barrier μέσα σε δουλειά (όλα τα μέλη)
 *   create_join   το ίδιο χωρίς δεξαμενή: pthread_create p-1 threads με άδεια συνάρτηση, και join
 * Ο τρόπος αναμονής της δεξαμενής από τις μεταβλητές του pool.h (TSNE_WAIT, TSNE_SPIN_US).
 * Μία εκτέλεση του t-SNE έχει 17 (k49) έως 44 (coPapersDBLP) δουλειές και 9 barriers. */
#include "pool.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static void empty_job(int t, void *c) { (void)t; (void)c; }

typedef struct { team_t *T; int reps; } bar_t;
static void barrier_job(int t, void *c) {
  bar_t *a = c;
  for (int k = 0; k < a->reps; k++) team_barrier(a->T, t);
}

static void *empty_thread(void *arg) { return arg; }

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median7(double *x) { qsort(x, 7, sizeof *x, cmp); return x[3]; }

int main(void) {
  team_t *T = team_current();               /* φτιάχνει τη δεξαμενή */
  int p = team_size(T);
  double run[7], bar[7], cj[7];
  for (int k = 0; k < 200; k++) team_run(T, empty_job, NULL);   /* προθέρμανση */

  for (int g = 0; g < 7; g++) {
    int reps = 2000;
    double t0 = now();
    for (int k = 0; k < reps; k++) team_run(T, empty_job, NULL);
    run[g] = 1e6 * (now() - t0) / reps;

    bar_t b = {T, 2000};
    t0 = now();
    team_run(T, barrier_job, &b);
    bar[g] = 1e6 * (now() - t0) / b.reps;

    int creps = 100;
    pthread_t th[256];
    t0 = now();
    for (int k = 0; k < creps; k++) {
      for (int t = 1; t < p && t < 256; t++) pthread_create(&th[t], NULL, empty_thread, NULL);
      for (int t = 1; t < p && t < 256; t++) pthread_join(th[t], NULL);
    }
    cj[g] = 1e6 * (now() - t0) / creps;
  }
  const char *w = getenv("TSNE_WAIT"), *s = getenv("TSNE_SPIN_US");
  printf("p=%d wait=%s spin_us=%s  team_run %.2f us  barrier %.2f us  create_join %.1f us\n",
         p, w ? w : "spin", s ? s : "default", median7(run), median7(bar), median7(cj));
  printf("csv,%d,%s,%s,%.3f,%.3f,%.2f\n", p, w ? w : "spin", s ? s : "default",
         median7(run), median7(bar), median7(cj));
  return 0;
}
