/* pool.c (Pthreads) -- η δεξαμενή threads, οι ομάδες, το μοίρασμα. Βλ. pool.h.
 *
 * Πώς περιμένει ένα thread (σημείο 2 του σχεδίου, CLAUDE.md):
 *   - spin: ξαναδιαβάζει μια μεταβλητή σε βρόχο, με _mm_pause() (λέει στον πυρήνα ότι
 *     περιμένουμε, ώστε να μην καίει πόρους του δεύτερου hardware thread). Ξυπνά σε
 *     ~0,5 μs, αλλά κρατά τον πυρήνα πιασμένο.
 *   - ύπνος: pthread_cond_wait ή pthread_barrier. Ελευθερώνει τον πυρήνα, αλλά στο WSL2 το
 *     ξύπνημα κοστίζει ~15 μs ανά thread: μια άδεια δουλειά ~250 μs στα 16 threads, έναντι
 *     ~0,6 μs με spin (scripts/pool_bench.c, results/timings/pool_bench_2026-11-27.csv).
 * Ο κανόνας, από τη μέτρηση (results/timings/pthreads_wait_2026-11-27.csv, 3 γραφήματα):
 *   - p <= λογικοί πυρήνες: spin SPIN_US_DEFAULT = 10 ms, μετά ύπνος. Κανείς άλλος δεν θέλει
 *     τον πυρήνα, και ένα spin που καλύπτει τα κενά ανάμεσα στις δουλειές (ο αρχηγός κάνει
 *     σειριακά κομμάτια, π.χ. τα prefix sums των επιπέδων) δεν αφήνει κανένα thread να
 *     κοιμηθεί μέσα σε μια εκτέλεση. Spin 10 ms: μέσα σε 5% από το καλύτερο σε 11 από 12
 *     (γράφημα, p = 8, 14, 15, 16)· 1 ms σε 10 από 12· ύπνος αμέσως 10-75% πιο αργός.
 *   - p > λογικοί πυρήνες (24, 32): pthread_barrier. Ένα thread που κάνει spin κλέβει τον πυρήνα
 *     από ένα που δουλεύει (spin 1 ms: 2-4 φορές πιο αργό)· και για τον ύπνο το pthread_barrier
 *     είναι πιο γρήγορο από το δικό μας cond_wait (barrier 189 έναντι 344 μs στα 24 threads).
 *     Καλύτερο και στα 6 σημεία (3 γραφήματα x 24, 32).
 * Για τις μετρήσεις: TSNE_SPIN_US=<μs> επιβάλλει spin (και για p > πυρήνες), TSNE_WAIT=pbarrier
 * επιβάλλει pthread_barrier, TSNE_WAIT=spin επιβάλλει spin με την προεπιλεγμένη διάρκεια.
 */
#define _GNU_SOURCE
#include "pool.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LINE 64                    /* μία γραμμή cache */
#define SPIN_US_DEFAULT 10000.0    /* 10 ms (βλ. αρχή) */

/* Κάθε μεταβλητή που την αλλάζουν πολλά threads είναι σε δική της γραμμή cache: αλλιώς
 * κάθε αλλαγή της «χτυπά» και τις γειτονικές (false sharing, σημείο 4). */
struct team {
  int size;                        /* πόσα μέλη */
  int base;                        /* ο αριθμός του μέλους 0 στη δεξαμενή (για τη μέτρηση) */
  job_fn fn;                       /* η τρέχουσα δουλειά (NULL: τέλος, τα threads φεύγουν) */
  void *ctx;
  double *slot;                    /* P x 8 doubles: μία θέση για ΚΑΘΕ thread της δεξαμενής
                                    * (βλ. team_slot: και οι βοηθοί από άλλη ομάδα έχουν θέση) */
  int helpable;                    /* ομάδα της επικάλυψης: δέχεται βοηθούς στις par_for */
  team_t *other;                   /* επικάλυψη: η άλλη ομάδα (αλλιώς NULL) */
  unsigned gen_base;               /* το job_gen στην αρχή μιας επικάλυψης (team_split_run) */
  pthread_mutex_t mtx;             /* για τον ύπνο: όποιος κοιμάται, κοιμάται εδώ */
  pthread_cond_t cv;
  pthread_barrier_t pb_start, pb_end, pb_mid;   /* μόνο με TSNE_WAIT=pbarrier */
  _Alignas(LINE) atomic_uint job_gen;    /* +1 σε κάθε νέα δουλειά */
  _Alignas(LINE) atomic_int pending;     /* πόσα μέλη (εκτός του αρχηγού) δεν τελείωσαν */
  _Alignas(LINE) atomic_llong next;      /* ο μετρητής κομματιών της par_for */
  _Alignas(LINE) atomic_int bar_count;   /* team_barrier: πόσοι λείπουν ακόμα */
  _Alignas(LINE) atomic_uint bar_gen;    /* team_barrier: +1 κάθε φορά που ανοίγει */
  _Alignas(LINE) atomic_int sleepers;    /* πόσοι κοιμούνται (να ξέρουμε αν θέλει ξύπνημα) */
  _Alignas(LINE) _Atomic(void *) open;   /* η τρέχουσα par_for, για τους βοηθούς (ή NULL) */
  _Alignas(LINE) atomic_int helpers;     /* πόσοι βοηθοί κοιτάζουν αυτή τη στιγμή το open */
  _Alignas(LINE) atomic_llong done_chunks; /* πόσα κομμάτια της τρέχουσας par_for τελείωσαν */
  _Alignas(LINE) atomic_int branch_done; /* ο κλάδος αυτής της ομάδας τελείωσε (επικάλυψη) */
#ifdef TSNE_PROFILE
  _Alignas(LINE) int phase;              /* σε ποια φάση ανήκουν οι δουλειές (prof_phase) */
  double t_pub;                          /* πότε δόθηκε η τρέχουσα δουλειά */
  double *t_end;                         /* size x 8: πότε τελείωσε κάθε μέλος */
#endif
};

static team_t *ROOT;               /* η ομάδα με όλα τα threads */
static int P;                      /* πόσα threads */
static long NCPU;                  /* λογικοί πυρήνες */
static double SPIN_S;              /* πόσο spin πριν τον ύπνο, σε δευτερόλεπτα */
static int PBARRIER;               /* TSNE_WAIT=pbarrier */
static int PIN;                    /* TSNE_PIN=1 */
static int *CPU_ORDER;             /* με ποια σειρά μοιράζονται οι πυρήνες (TSNE_PIN) */
static pthread_t *TH;
static pthread_once_t ONCE = PTHREAD_ONCE_INIT;
static _Thread_local team_t *CUR;  /* η τρέχουσα ομάδα αυτού του thread */

static void *xalloc(size_t bytes) {
  void *p = aligned_alloc(LINE, (bytes + LINE - 1) / LINE * LINE);
  if (!p) { fprintf(stderr, "pool: out of memory\n"); exit(1); }
  memset(p, 0, (bytes + LINE - 1) / LINE * LINE);
  return p;
}

/* ---- Μέτρηση ανά thread (σημείο 16) ----------------------------------------------------
 * Για κάθε thread και φάση, αθροίζονται (ανά εκτέλεση, χωρίς την προθέρμανση):
 *   work   χρόνος μέσα σε δουλειές, χωρίς τις αναμονές στα team_barrier
 *   bar    αναμονή στα team_barrier μέσα σε δουλειές
 *   start  πόσο αργά ξεκίνησε τη δουλειά μετά από τη στιγμή που δόθηκε (ξύπνημα)
 *   endw   πόσο περίμενε στο τέλος της δουλειάς τους πιο αργούς
 *   chunks πόσα κομμάτια πήρε (par_for)
 * Ένα thread που το διέκοψε το λειτουργικό φαίνεται ως μεγάλο start ή work, με μεγάλο endw
 * σε όλους τους άλλους. */
#ifdef TSNE_PROFILE
static const char *PHNAME[PH_N] = {"beta", "symmetrize", "attraction", "build", "centers",
                                   "walk", "gradient", "direct", "overlap"};
typedef struct {
  double work[PH_N], bar[PH_N], start[PH_N], endw[PH_N];
  long long chunks[PH_N], jobs[PH_N];
} prof_t;                          /* 384 bytes: πολλαπλάσιο της γραμμής cache */
static prof_t *PROF;
static long long CALLS[PH_N];      /* πόσες φορές άρχισε κάθε φάση (1η = προθέρμανση) */
static double JOBTIME[PH_N];       /* χρόνος του αρχηγού μέσα σε δουλειές */
#define COUNTING(T) (__atomic_load_n(&CALLS[(T)->phase], __ATOMIC_RELAXED) > 1)

/* Με επικάλυψη, δύο αρχηγοί αλλάζουν φάσεις ταυτόχρονα: γι' αυτό atomic. */
void prof_phase(team_t *T, int ph) { T->phase = ph; __atomic_fetch_add(&CALLS[ph], 1, __ATOMIC_RELAXED); }

static void prof_print(void) {
  printf("per-thread profile (ms per run, warm-up excluded; threads = %d)\n", P);
  printf("prof,phase,thread,work_ms,barrier_ms,start_delay_ms,end_wait_ms,chunks,jobs\n");
  for (int ph = 0; ph < PH_N; ph++) {
    if (CALLS[ph] < 2) continue;
    double runs = (double)(CALLS[ph] - 1);
    for (int t = 0; t < P; t++) {
      prof_t *q = &PROF[t];
      printf("prof,%s,%d,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f\n", PHNAME[ph], t,
             1e3 * (q->work[ph] - q->bar[ph]) / runs, 1e3 * q->bar[ph] / runs,
             1e3 * q->start[ph] / runs, 1e3 * q->endw[ph] / runs,
             q->chunks[ph] / runs, q->jobs[ph] / runs);
    }
    printf("prof_jobs,%s,%.4f\n", PHNAME[ph], 1e3 * JOBTIME[ph] / runs);
  }
}
#endif

/* ---- Αναμονή: spin για SPIN_S, μετά ύπνος -----------------------------------------------
 * Ο ύπνος χωρίς χαμένο ξύπνημα: όποιος κοιμάται, αυξάνει το sleepers και ξανακοιτάζει τη
 * συνθήκη ΜΕΣΑ στο mutex· όποιος ξυπνά, πρώτα αλλάζει τη μεταβλητή και μετά κοιτάζει το
 * sleepers. Με seq_cst atomics, τουλάχιστον ένας από τους δύο βλέπει την αλλαγή του άλλου:
 * ή ο πρώτος βλέπει τη νέα τιμή και δεν κοιμάται, ή ο δεύτερος βλέπει sleepers > 0 και
 * κάνει broadcast (κρατώντας το mutex, άρα αφού ο πρώτος έχει μπει στο cond_wait). */
static void notify(team_t *T) {
  if (atomic_load(&T->sleepers) > 0) {
    pthread_mutex_lock(&T->mtx);
    pthread_cond_broadcast(&T->cv);
    pthread_mutex_unlock(&T->mtx);
  }
}

/* Περιμένει ώσπου *w != old. */
static void wait_change(team_t *T, atomic_uint *w, unsigned old) {
  if (atomic_load_explicit(w, memory_order_acquire) != old) return;
  if (SPIN_S > 0.0) {
    double t0 = now();
    do {
      for (int k = 0; k < 64; k++) {        /* το ρολόι κοστίζει ~20 ns: όχι σε κάθε γύρο */
        if (atomic_load_explicit(w, memory_order_acquire) != old) return;
        _mm_pause();
      }
    } while (now() - t0 < SPIN_S);
  }
  pthread_mutex_lock(&T->mtx);
  atomic_fetch_add(&T->sleepers, 1);
  while (atomic_load(w) == old) pthread_cond_wait(&T->cv, &T->mtx);
  atomic_fetch_sub(&T->sleepers, 1);
  pthread_mutex_unlock(&T->mtx);
}

/* Περιμένει ώσπου *w == 0 (ο αρχηγός, για να τελειώσουν όλοι). */
static void wait_zero(team_t *T, atomic_int *w) {
  if (atomic_load_explicit(w, memory_order_acquire) == 0) return;
  if (SPIN_S > 0.0) {
    double t0 = now();
    do {
      for (int k = 0; k < 64; k++) {
        if (atomic_load_explicit(w, memory_order_acquire) == 0) return;
        _mm_pause();
      }
    } while (now() - t0 < SPIN_S);
  }
  pthread_mutex_lock(&T->mtx);
  atomic_fetch_add(&T->sleepers, 1);
  while (atomic_load(w) != 0) pthread_cond_wait(&T->cv, &T->mtx);
  atomic_fetch_sub(&T->sleepers, 1);
  pthread_mutex_unlock(&T->mtx);
}

/* ---- Η δουλειά -------------------------------------------------------------------------- */

/* Το μέλος t τρέχει την τρέχουσα δουλειά (και, με -DTSNE_PROFILE, κρατά χρόνους). */
static void run_member(team_t *T, int t) {
#ifdef TSNE_PROFILE
  double s = now();
  T->fn(t, T->ctx);
  double e = now();
  if (COUNTING(T)) {
    PROF[T->base + t].start[T->phase] += s - T->t_pub;
    PROF[T->base + t].work[T->phase] += e - s;
  }
  T->t_end[(size_t)t * 8] = e;
#else
  T->fn(t, T->ctx);
#endif
}

/* Τα μέλη 1 ... size-1: περιμένουν δουλειά, την κάνουν, ξαναπεριμένουν. Επιστρέφει όταν η
 * δουλειά είναι NULL (τέλος). Το seen αρχίζει από την τιμή του job_gen ΠΡΙΝ από την πρώτη
 * δουλειά (0 για τη δεξαμενή, gen_base για τις ομάδες της επικάλυψης), και όχι από ό,τι
 * διαβάσουμε τώρα: μπορεί ο αρχηγός να έχει ήδη δώσει την πρώτη δουλειά πριν φτάσουμε εδώ. */
static void serve(team_t *T, int t, unsigned seen) {
  for (;;) {
    if (PBARRIER) {
      pthread_barrier_wait(&T->pb_start);
      if (!T->fn) return;
      run_member(T, t);
      pthread_barrier_wait(&T->pb_end);
      continue;
    }
    wait_change(T, &T->job_gen, seen);
    seen++;                     /* ακριβώς μία νέα δουλειά: η επόμενη δίνεται μόνο αφού
                                 * τελειώσουν όλοι αυτήν (wait_zero στην team_run) */
    if (!T->fn) return;
    run_member(T, t);
    if (atomic_fetch_sub(&T->pending, 1) == 1) notify(T);   /* ο τελευταίος ξυπνά τον αρχηγό */
  }
}

void team_run(team_t *T, job_fn fn, void *ctx) {
  T->fn = fn;
  T->ctx = ctx;
#ifdef TSNE_PROFILE
  T->t_pub = now();
#endif
  if (T->size == 1) {
    run_member(T, 0);
  } else if (PBARRIER) {
    pthread_barrier_wait(&T->pb_start);
    run_member(T, 0);
    pthread_barrier_wait(&T->pb_end);
  } else {
    atomic_store_explicit(&T->pending, T->size - 1, memory_order_relaxed);
    atomic_fetch_add(&T->job_gen, 1);   /* seq_cst: όποιος δει τη νέα τιμή βλέπει και fn, ctx */
    notify(T);
    run_member(T, 0);
    wait_zero(T, &T->pending);
  }
  T->ctx = NULL;     /* τα δεδομένα ήταν στη στοίβα του αρχηγού: δεν ισχύουν πια */
#ifdef TSNE_PROFILE
  if (COUNTING(T)) {
    double done = now();
    for (int t = 0; t < T->size; t++) {
      PROF[T->base + t].endw[T->phase] += done - T->t_end[(size_t)t * 8];
      PROF[T->base + t].jobs[T->phase]++;
    }
    JOBTIME[T->phase] += done - T->t_pub;
  }
#endif
}

/* Barrier με «γενιές»: ο τελευταίος που φτάνει ξαναγεμίζει τον μετρητή και αυξάνει το
 * bar_gen· οι άλλοι περιμένουν να αλλάξει το bar_gen που είδαν όταν έφτασαν. */
void team_barrier(team_t *T, int t) {
  (void)t;
  if (T->size == 1) return;
#ifdef TSNE_PROFILE
  double b0 = now();
#endif
  if (PBARRIER) {
    pthread_barrier_wait(&T->pb_mid);
  } else {
    unsigned g = atomic_load_explicit(&T->bar_gen, memory_order_acquire);
    if (atomic_fetch_sub(&T->bar_count, 1) == 1) {
      atomic_store_explicit(&T->bar_count, T->size, memory_order_relaxed);
      atomic_fetch_add(&T->bar_gen, 1);
      notify(T);
    } else {
      wait_change(T, &T->bar_gen, g);
    }
  }
#ifdef TSNE_PROFILE
  if (COUNTING(T)) PROF[T->base + t].bar[T->phase] += now() - b0;
#endif
}

/* ---- Μοίρασμα ---------------------------------------------------------------------------- */

typedef struct {
  team_t *T;
  chunk_fn fn;
  void *ctx;
  int64_t n, chunk, nchunks;
  int fence;
} pfor_t;

static void pfor_job(int t, void *c) {
  pfor_t *a = c;
  int64_t k, taken = 0;
  /* relaxed αρκεί: ο μετρητής μοιράζει μόνο αριθμούς, τα δεδομένα δεν περνούν μέσα από
   * αυτόν (ό,τι γράφει ένα κομμάτι το βλέπουν οι άλλοι μετά το τέλος της δουλειάς). */
  while ((k = atomic_fetch_add_explicit(&a->T->next, 1, memory_order_relaxed)) < a->nchunks) {
    int64_t lo = k * a->chunk, hi = lo + a->chunk < a->n ? lo + a->chunk : a->n;
    a->fn(lo, hi, t, a->ctx);
    if (a->T->helpable) atomic_fetch_add(&a->T->done_chunks, 1);
    taken++;
  }
  if (a->fence) _mm_sfence();
#ifdef TSNE_PROFILE
  if (COUNTING(a->T)) PROF[a->T->base + t].chunks[a->T->phase] += taken;
#else
  (void)taken;
#endif
}

void par_for(team_t *T, int64_t n, int64_t chunk, chunk_fn fn, void *ctx, int fence) {
  if (n <= 0) return;
  if (chunk < 1) chunk = 1;
  pfor_t a = {T, fn, ctx, n, chunk, (n + chunk - 1) / chunk, fence};
  atomic_store_explicit(&T->next, 0, memory_order_relaxed);   /* το δημοσιεύει η team_run */
  if (T->helpable) {
    /* Επικάλυψη: από εδώ μπορούν να παίρνουν κομμάτια και βοηθοί από την άλλη ομάδα (help). */
    atomic_store_explicit(&T->done_chunks, 0, memory_order_relaxed);
    atomic_store(&T->open, &a);
  }
  team_run(T, pfor_job, &a);
  if (T->helpable) {
    /* Τέλος μόνο όταν τελειώσουν και τα κομμάτια των βοηθών (τα μέλη έχουν ήδη τελειώσει)·
     * και κανένας βοηθός δεν κρατά πια δείκτη στο a, που είναι στη στοίβα μας. Ο βοηθός
     * αυξάνει το helpers ΠΡΙΝ διαβάσει το open, εμείς μηδενίζουμε το open ΠΡΙΝ κοιτάξουμε το
     * helpers (seq_cst): αν είδε το παλιό open, τον βλέπουμε στο helpers και τον περιμένουμε. */
    while (atomic_load(&T->done_chunks) < a.nchunks) _mm_pause();
    atomic_store(&T->open, NULL);
    while (atomic_load(&T->helpers) > 0) _mm_pause();
  }
}

typedef struct { chunk_fn fn; void *ctx; int64_t n; int p; } pstatic_t;

static void pstatic_job(int t, void *c) {
  pstatic_t *a = c;
  int64_t lo = a->n * t / a->p, hi = a->n * (t + 1) / a->p;
  if (lo < hi) a->fn(lo, hi, t, a->ctx);
}

void par_static(team_t *T, int64_t n, chunk_fn fn, void *ctx) {
  if (n <= 0) return;
  pstatic_t a = {fn, ctx, n, T->size};
  team_run(T, pstatic_job, &a);
}

/* Η θέση του thread base + t της δεξαμενής. Ένας βοηθός από άλλη ομάδα καλείται με t = (ο
 * αριθμός του στη δεξαμενή) - base, που μπορεί να είναι και αρνητικό: παίρνει έτσι τη ΔΙΚΗ του
 * θέση, και τα αθροίσματά του δεν χάνονται (βλ. walk.c: άθροισμα σε όλες τις θέσεις). */
double *team_slot(team_t *T, int t) { return T->slot + (size_t)(T->base + t) * 8; }
double *team_slot_at(team_t *T, int g) { return T->slot + (size_t)g * 8; }
int team_nslots(const team_t *T) { (void)T; return P; }
int team_size(const team_t *T) { return T->size; }

/* Πόσα threads μπορεί να έχει μια par_for αυτής της ομάδας ΤΩΡΑ: τα μέλη της, και στην επικάλυψη
 * και όλα της άλλης ομάδας, αν εκείνη τελείωσε τον κλάδο της (τότε βοηθούν). */
int team_reach(team_t *T) {
  return T->size + (T->other && atomic_load(&T->other->branch_done) ? T->other->size : 0);
}

/* ---- Δημιουργία ------------------------------------------------------------------------- */

static team_t *team_new(int size, int base) {
  team_t *T = xalloc(sizeof *T);
  T->size = size;
  T->base = base;
  T->slot = xalloc((size_t)P * 8 * sizeof(double));
  pthread_mutex_init(&T->mtx, NULL);
  pthread_cond_init(&T->cv, NULL);
  pthread_barrier_init(&T->pb_start, NULL, (unsigned)size);
  pthread_barrier_init(&T->pb_end, NULL, (unsigned)size);
  pthread_barrier_init(&T->pb_mid, NULL, (unsigned)size);
  atomic_init(&T->bar_count, size);
#ifdef TSNE_PROFILE
  T->t_end = xalloc((size_t)size * 8 * sizeof(double));
#endif
  return T;
}

static void team_free(team_t *T) {
  pthread_mutex_destroy(&T->mtx);
  pthread_cond_destroy(&T->cv);
  pthread_barrier_destroy(&T->pb_start);
  pthread_barrier_destroy(&T->pb_end);
  pthread_barrier_destroy(&T->pb_mid);
  free(T->slot);
#ifdef TSNE_PROFILE
  free(T->t_end);
#endif
  free(T);
}

/* ---- Επικάλυψη: δύο ομάδες ταυτόχρονα, με «βοήθεια» (σημείο 17) -----------------------------
 *
 * Τα threads 0 ... k-1 γίνονται η ομάδα 0 (αρχηγός το 0, δηλαδή το κύριο thread), τα k ... P-1
 * η ομάδα 1 (αρχηγός το k). Κάθε αρχηγός τρέχει τον κλάδο του με τρέχουσα ομάδα τη δική του
 * (team_current), άρα οι φάσεις μοιράζουν τη δουλειά τους μόνο στα μέλη της.
 *
 * Βοήθεια: όταν μια ομάδα τελειώσει τον κλάδο της, όλα της τα threads παίρνουν κομμάτια από
 * όποια par_for τρέχει εκείνη τη στιγμή η άλλη ομάδα (ίδιος μετρητής κομματιών), ώσπου να
 * τελειώσει κι εκείνη. Έτσι ένα λάθος μοίρασμα των threads διορθώνεται μόνο του: αν ο ένας
 * κλάδος είναι πολύ μικρότερος (com-Amazon), τα threads του πάνε στον άλλον. Οι δουλειές που
 * δεν είναι par_for (ίσα μπλοκ, radix, μετρητές της συμμετρικοποίησης) θέλουν ακριβώς τα μέλη
 * της ομάδας και δεν δέχονται βοηθούς: εκεί οι βοηθοί περιμένουν την επόμενη par_for. */
static team_t *SPLIT[2];
static int SPLIT_K;

static void help(team_t *O, int g) {
  int t = g - O->base;                    /* βλ. team_slot */
  while (!atomic_load(&O->branch_done)) {
    atomic_fetch_add(&O->helpers, 1);
    pfor_t *a = atomic_load(&O->open);
    int64_t taken = 0;
    if (a) {
      int64_t k;
      while ((k = atomic_fetch_add_explicit(&O->next, 1, memory_order_relaxed)) < a->nchunks) {
        int64_t lo = k * a->chunk, hi = lo + a->chunk < a->n ? lo + a->chunk : a->n;
        a->fn(lo, hi, t, a->ctx);
        atomic_fetch_add(&O->done_chunks, 1);
        taken++;
      }
      if (taken && a->fence) _mm_sfence();
#ifdef TSNE_PROFILE
      if (taken && COUNTING(O)) PROF[g].chunks[O->phase] += taken;
#endif
    }
    atomic_fetch_sub(&O->helpers, 1);
    /* Καμία par_for ανοιχτή: αφήνουμε την CPU σε όποιον τη θέλει (sched_yield επιστρέφει
     * αμέσως αν δεν τη θέλει κανείς). Έτσι μια άλλη διεργασία παίρνει τη δική μας CPU, αντί να
     * διακόψει ένα thread που δουλεύει (το φαινόμενο των 16 threads). */
    if (!taken) sched_yield();
  }
}

/* Ο αρχηγός τελείωσε τον κλάδο: δουλειά NULL (τα μέλη βγαίνουν από τη serve) και branch_done. */
static void team_end(team_t *T) {
  T->fn = NULL;
  if (T->size > 1) {
    if (PBARRIER) {
      pthread_barrier_wait(&T->pb_start);
    } else {
      atomic_fetch_add(&T->job_gen, 1);
      notify(T);
    }
  }
  atomic_store(&T->branch_done, 1);
}

typedef struct { int k; void (*fn[2])(void *); void *ctx; } split_t;

static void split_job(int t, void *c) {
  split_t *a = c;
  int side = t < a->k ? 0 : 1;
  team_t *T = SPLIT[side], *O = SPLIT[1 - side];
  int i = t - T->base;                    /* ο αριθμός μου μέσα στην ομάδα μου */
  if (i == 0) {
    team_t *old = CUR;
    CUR = T;
    a->fn[side](a->ctx);
    CUR = old;
    team_end(T);
  } else {
    serve(T, i, T->gen_base);
  }
  help(O, t);
}

void team_split_run(int k, void (*fnA)(void *), void (*fnB)(void *), void *ctx) {
  team_t *R = team_current();
  if (R != ROOT || P < 2) { fnA(ctx); fnB(ctx); return; }   /* 1 thread: ο ένας μετά τον άλλον */
  if (k < 1) k = 1;
  if (k > P - 1) k = P - 1;
  if (SPLIT_K != k) {
    for (int s = 0; s < 2; s++) if (SPLIT[s]) team_free(SPLIT[s]);
    SPLIT[0] = team_new(k, 0);
    SPLIT[1] = team_new(P - k, k);
    SPLIT[0]->helpable = SPLIT[1]->helpable = 1;
    SPLIT[0]->other = SPLIT[1];
    SPLIT[1]->other = SPLIT[0];
    SPLIT_K = k;
  }
  for (int s = 0; s < 2; s++) {
    SPLIT[s]->gen_base = atomic_load(&SPLIT[s]->job_gen);
    atomic_store(&SPLIT[s]->branch_done, 0);
  }
  split_t a = {k, {fnA, fnB}, ctx};
  PROF_PHASE(ROOT, PH_SPLIT);
  team_run(ROOT, split_job, &a);
}

/* TSNE_PIN=1: η σειρά των πυρήνων. Πρώτα ένα hardware thread από κάθε φυσικό πυρήνα, μετά τα
 * δεύτερα: έτσι ως 8 threads (εδώ) κανένα δεν μοιράζεται πυρήνα με άλλο. Ποια hardware
 * threads είναι στον ίδιο πυρήνα το λέει το Linux (thread_siblings_list, π.χ. «0-1»): ένα
 * είναι «πρώτο» αν είναι το μικρότερο της λίστας του. (Στο WSL2 αυτά τα βλέπει η εικονική
 * μηχανή· πού τρέχουν στ' αλήθεια το αποφασίζουν τα Windows.) */
static void cpu_order_init(void) {
  CPU_ORDER = malloc((size_t)NCPU * sizeof *CPU_ORDER);
  int *first = malloc((size_t)NCPU * sizeof *first), k = 0;
  for (long c = 0; c < NCPU; c++) {
    char path[128];
    int lowest = (int)c;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", c);
    FILE *f = fopen(path, "r");
    if (f) { if (fscanf(f, "%d", &lowest) != 1) lowest = (int)c; fclose(f); }
    first[c] = (lowest == c);
  }
  for (int pass = 1; pass >= 0; pass--)
    for (long c = 0; c < NCPU; c++)
      if (first[c] == pass) CPU_ORDER[k++] = (int)c;
  free(first);
}

static void pin_self(int t) {
  if (!PIN) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(CPU_ORDER[t % NCPU], &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

static void *worker(void *arg) {
  int t = (int)(intptr_t)arg;
  pin_self(t);
  CUR = ROOT;
  serve(ROOT, t, 0);
  return NULL;
}

/* Στο τέλος του προγράμματος: δουλειά NULL, τα threads επιστρέφουν, τα περιμένουμε. */
static void pool_exit(void) {
  ROOT->fn = NULL;
  if (P > 1) {
    if (PBARRIER) {
      pthread_barrier_wait(&ROOT->pb_start);
    } else {
      atomic_fetch_add(&ROOT->job_gen, 1);
      notify(ROOT);
    }
    for (int t = 1; t < P; t++) pthread_join(TH[t], NULL);
  }
#ifdef TSNE_PROFILE
  prof_print();
#endif
}

static void pool_init(void) {
  NCPU = sysconf(_SC_NPROCESSORS_ONLN);
  if (NCPU < 1) NCPU = 1;
  const char *s = getenv("TSNE_THREADS");
  P = s && atoi(s) > 0 ? atoi(s) : (int)NCPU;
  const char *wait = getenv("TSNE_WAIT"), *spin = getenv("TSNE_SPIN_US");
  PBARRIER = wait && !strcmp(wait, "pbarrier");
  if (!wait && !spin && P > NCPU) PBARRIER = 1;   /* ο κανόνας (βλ. αρχή): p > πυρήνες -> barrier */
  s = getenv("TSNE_PIN");
  PIN = s && atoi(s);
  double us = SPIN_US_DEFAULT;
  if (spin) us = atof(spin);
  SPIN_S = us * 1e-6;
  if (PIN) cpu_order_init();
#ifdef TSNE_PROFILE
  PROF = xalloc((size_t)P * sizeof *PROF);
#endif
  ROOT = team_new(P, 0);
  TH = malloc((size_t)P * sizeof *TH);
  pin_self(0);
  for (int t = 1; t < P; t++)
    if (pthread_create(&TH[t], NULL, worker, (void *)(intptr_t)t)) {
      fprintf(stderr, "pool: pthread_create failed\n");
      exit(1);
    }
  atexit(pool_exit);
}

team_t *team_current(void) {
  if (!CUR) {
    pthread_once(&ONCE, pool_init);
    CUR = ROOT;
  }
  return CUR;
}
