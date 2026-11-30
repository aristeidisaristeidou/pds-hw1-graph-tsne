/* tree_bench.c -- πρωτότυπο, ΟΧΙ μέρος του repository. Πάνω στο 30f2a91.
 * Η κατασκευή + κέντρα του adaptive δέντρου της έκδοσης με την οποία χτίζεται (εδώ:
 * src/cilk/tree_adaptive.c), για διάφορα TSNE_BLOCKS (μπλοκ του radix sort = TSNE_BLOCKS x
 * workers), εναλλάξ σε γύρους. Τα σημεία: το Y0 ενός γραφήματος, ή n συνθετικά (25 ομάδες).
 *   CILK_NWORKERS=16 ./tree_bench_cilk data/<graph> | -s <n>
 * Ανάμεσα στις κατασκευές διαβάζεται ένας πίνακας 64 MB, ώστε η κατασκευή να βρίσκει τις
 * caches «κρύες», όπως μέσα σε μια πραγματική εκτέλεση (μετά την έλξη). */
#define _POSIX_C_SOURCE 200112L
#include "tsne.h"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static uint64_t rs = 88172645463325252ull;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static char FL[64 << 20]; static volatile double sink;
static void flush(void) { double s = 0; for (size_t k = 0; k < sizeof FL; k += 64) { FL[k]++; s += FL[k]; } sink = s; }
int main(int argc, char **argv) {
  int64_t n; double *Y; char title[128];
  if (argc >= 3 && !strcmp(argv[1], "-s")) {
    n = atoll(argv[2]); Y = malloc(2 * n * 8); snprintf(title, sizeof title, "synthetic n=%lld", (long long)n);
    for (int64_t i = 0; i < n; i++) { double cx = 10.0 * (int)(rnd() * 5), cy = 10.0 * (int)(rnd() * 5);
      Y[2 * i] = cx + 3.0 * (rnd() + rnd() - 1.0); Y[2 * i + 1] = cy + 3.0 * (rnd() + rnd() - 1.0); }
  } else { state_t S; if (argc < 2 || read_state(argv[1], &S)) return 1; n = S.n; Y = S.Y0; snprintf(title, sizeof title, "%s", argv[1]); }
  const char *CF[] = {"1", "2", "4", "8"}; enum { NC = 4, ROUNDS = 5, K = 9 };
  static double t[NC][ROUNDS * K];
  static atree_t T[NC];
  for (int r = -1; r < ROUNDS; r++)
    for (int c = 0; c < NC; c++) { setenv("TSNE_BLOCKS", CF[c], 1);
      for (int k = 0; k < (r < 0 ? 2 : K); k++) { flush(); double t0 = now(); atree_build(&T[c], Y, n, 16, 16); atree_centers(&T[c]);
        if (r >= 0) t[c][r * K + k] = now() - t0; } }
  printf("== %s: n %lld, quads %lld\n", title, (long long)n, (long long)T[0].bh.nquad);
  for (int c = 0; c < NC; c++) { qsort(t[c], ROUNDS * K, 8, cmpd);
    printf("  μπλοκ = %s x workers   %8.3f ms  [%.3f-%.3f]\n", CF[c], 1e3 * t[c][ROUNDS * K / 2], 1e3 * t[c][ROUNDS * K / 4], 1e3 * t[c][3 * ROUNDS * K / 4]); }
  return 0;
}
