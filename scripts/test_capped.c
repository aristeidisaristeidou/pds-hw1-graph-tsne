/* test_capped.c -- τεστ της capped_for (src/cilk/grain.h: οι βρόχοι του κλάδου A με το πολύ kA
 * workers στην επιλογή -overlap του Cilk), 27/11. Για πολλά πλήθη κομματιών nc, kA και στιγμές που ο
 * «R» σηκώνει τη σημαία OV_R_DONE (από άλλο strand, ή από μέσα από το κομμάτι trigger, ή ποτέ):
 *   - κάθε κομμάτι γίνεται ακριβώς μία φορά·
 *   - πριν από τη σημαία δουλεύουν ταυτόχρονα το πολύ kA workers·
 *   - μετά από αυτήν μπαίνουν και άλλοι (η «βοήθεια»).
 * Από τη ρίζα του repository:
 *   CC=/opt/opencilk-3.0.0/bin/clang
 *   $CC -std=gnu11 -O2 -march=native -fopencilk -Isrc/cilk -Isrc/common -Istarter \
 *       scripts/test_capped.c src/common/check.c -o build/test_capped
 *   CILK_NWORKERS=8 build/test_capped
 * Με τον Cilksan (races): ίδια εντολή με -O1 -g -fsanitize=cilk αντί για -O2 (στη σειριακή εκτέλεσή του
 * η σημαία από άλλο strand σηκώνεται πριν από τον βρόχο, γι' αυτό και οι δοκιμές με το trigger).
 * Για ολόκληρο το πρόγραμμα με τον Cilksan: όλα τα src του build/cilk με -fsanitize=cilk, και ένα κενό
 * void __csan_llvm_x86_sse_sfence(void) {} σε χωριστό αρχείο χωρίς sanitizer (ο Cilksan δεν έχει δικό
 * του για το _mm_sfence). */
#include "grain.h"
#include <stdio.h>

int OV_CAP = 0;
atomic_int OV_R_DONE = 0;

#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static atomic_int cnt[40000];
static atomic_int before_w[64], after_w[64];   /* ποιοι workers έτρεξαν κομμάτια πριν / μετά */
static atomic_int live, live_max;              /* πόσοι μέσα σε fn ταυτόχρονα πριν τη σημαία */

static void spin_us(double us) { double t0 = now(); while ((now() - t0) * 1e6 < us) {} }
static int64_t trigger = -1;

static void fn(int64_t c, void *ctx) {
  (void)ctx;
  int done = atomic_load(&OV_R_DONE);
  unsigned w = __cilkrts_get_worker_number();
  if (!done) {
    int l = atomic_fetch_add(&live, 1) + 1, m = atomic_load(&live_max);
    while (l > m && !atomic_compare_exchange_weak(&live_max, &m, l)) {}
    atomic_store(&before_w[w], 1);
  } else atomic_store(&after_w[w], 1);
  atomic_fetch_add(&cnt[c], 1);
  if (c == trigger) atomic_store(&OV_R_DONE, 1);   /* η σημαία στη μέση του βρόχου */
  spin_us(2);
  if (!done) atomic_fetch_sub(&live, 1);
}

static void r_branch(double delay_us) { spin_us(delay_us); atomic_store(&OV_R_DONE, 1); }

int main(void) {
  int p = (int)__cilkrts_get_nworkers();
  printf("workers %d\n", p);
  const int64_t ncs[] = {1, 2, 3, 7, 10, 64, 1000, 30001};
  const int ks[] = {1, 2, 3, 4, 7};
  const double delays[] = {0, 50, 500, 5000, 1e6};
  int bad = 0, tests = 0, helped = 0, over = 0;
  for (int a = 0; a < 8; a++) for (int b = 0; b < 5; b++) for (int d = 0; d < 5; d++) {
    int64_t nc = ncs[a];
    for (int64_t c = 0; c < nc; c++) atomic_store(&cnt[c], 0);
    for (int w = 0; w < 64; w++) { atomic_store(&before_w[w], 0); atomic_store(&after_w[w], 0); }
    atomic_store(&live, 0); atomic_store(&live_max, 0);
    OV_CAP = ks[b];
    atomic_store(&OV_R_DONE, 0);
    cilk_spawn r_branch(delays[d]);
    capped_for(nc, fn, NULL);
    cilk_sync;
    OV_CAP = 0;
    tests++;
    for (int64_t c = 0; c < nc; c++)
      if (atomic_load(&cnt[c]) != 1) { bad++; printf("BAD nc %lld k %d delay %g chunk %lld count %d\n",
                                         (long long)nc, ks[b], delays[d], (long long)c, atomic_load(&cnt[c])); break; }
    int nb = 0, na = 0;
    for (int w = 0; w < 64; w++) { nb += atomic_load(&before_w[w]); na += atomic_load(&after_w[w]); }
    if (atomic_load(&live_max) > ks[b] && nc > ks[b]) over++;
    if (na > ks[b]) helped++;
    if (nc == 30001)
      printf("nc %5lld kA %d R after %7.0f us: max at once before flag %d, workers before %2d, after %2d\n",
             (long long)nc, ks[b], delays[d], atomic_load(&live_max), nb, na);
  }
  printf("%d tests, %d with a chunk not done exactly once, %d with more than kA at once before the flag, "
         "%d where more than kA workers ran chunks after it\n", tests, bad, over, helped);
  /* Χωρίς «R»: η σημαία από το κομμάτι trigger (ή ποτέ, trigger = -1). Έτσι και στη σειριακή
   * εκτέλεση του Cilksan περνάμε από τα σκέλη και από τη μετατροπή τους σε cilk_for. */
  int bad2 = 0, tests2 = 0;
  const int64_t trig[] = {-1, 0, 1, 5, 500, 29999};
  for (int a = 0; a < 8; a++) for (int b = 0; b < 5; b++) for (int d = 0; d < 6; d++) {
    int64_t nc = ncs[a];
    for (int64_t c = 0; c < nc; c++) atomic_store(&cnt[c], 0);
    trigger = trig[d];
    OV_CAP = ks[b];
    atomic_store(&OV_R_DONE, 0);
    capped_for(nc, fn, NULL);
    OV_CAP = 0;
    trigger = -1;
    tests2++;
    for (int64_t c = 0; c < nc; c++)
      if (atomic_load(&cnt[c]) != 1) { bad2++; break; }
  }
  printf("flag from inside: %d tests, %d with a chunk not done exactly once\n", tests2, bad2);
  return bad || over || bad2;
}
