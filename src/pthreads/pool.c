/* pool.c (Pthreads) -- η δεξαμενή threads, οι ομάδες, το μοίρασμα. Βλ. pool.h.
 *
 * Πώς περιμένει ένα thread (σημείο 2 του σχεδίου, CLAUDE.md):
 *   - spin: ξαναδιαβάζει μια μεταβλητή σε βρόχο, με _mm_pause() (λέει στον πυρήνα ότι
 *     περιμένουμε, ώστε να μην καίει πόρους του δεύτερου hardware thread). Ξυπνά σε
 *     ~100 ns, αλλά κρατά τον πυρήνα πιασμένο.
 *   - ύπνος: pthread_cond_wait. Ελευθερώνει τον πυρήνα, αλλά το ξύπνημα κοστίζει μερικά μs.
 * Κάνουμε spin για SPIN μs και μετά κοιμόμαστε, όπως η libgomp. Ο κανόνας: όταν τα threads
 * είναι ως όσοι οι λογικοί πυρήνες, κανείς άλλος δεν θέλει τον πυρήνα, άρα αξίζει το spin·
 * όταν είναι περισσότερα (24, 32), ένα thread που κάνει spin κλέβει τον πυρήνα από ένα άλλο
 * που έχει δουλειά, άρα κοιμόμαστε σχεδόν αμέσως (SPIN_OVER_US).
 * Το SPIN_US είναι υπερπαράμετρος (μετριέται, TSNE_SPIN_US)· σε μs και όχι σε επαναλήψεις,
 * ώστε να μην εξαρτάται από την ταχύτητα του επεξεργαστή.
 * TSNE_WAIT=pbarrier: αντί για όλα αυτά, pthread_barrier (κοιμάται αμέσως· σημείο 2α).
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
#define SPIN_US_DEFAULT 1000.0     /* προσωρινό, θα βγει από τη μέτρηση του σημείου 2 */
#define SPIN_OVER_US 2.0           /* p > λογικοί πυρήνες: σχεδόν αμέσως ύπνος */

/* Κάθε μεταβλητή που την αλλάζουν πολλά threads είναι σε δική της γραμμή cache: αλλιώς
 * κάθε αλλαγή της «χτυπά» και τις γειτονικές (false sharing, σημείο 4). */
struct team {
  int size;                        /* πόσα μέλη */
  int base;                        /* ο αριθμός του μέλους 0 στη δεξαμενή (για τη μέτρηση) */
  job_fn fn;                       /* η τρέχουσα δουλειά (NULL: τέλος, τα threads φεύγουν) */
  void *ctx;
  double *slot;                    /* size x 8 doubles, βλ. team_slot */
  pthread_mutex_t mtx;             /* για τον ύπνο: όποιος κοιμάται, κοιμάται εδώ */
  pthread_cond_t cv;
  pthread_barrier_t pb_start, pb_end, pb_mid;   /* μόνο με TSNE_WAIT=pbarrier */
  _Alignas(LINE) atomic_uint job_gen;    /* +1 σε κάθε νέα δουλειά */
  _Alignas(LINE) atomic_int pending;     /* πόσα μέλη (εκτός του αρχηγού) δεν τελείωσαν */
  _Alignas(LINE) atomic_llong next;      /* ο μετρητής κομματιών της par_for */
  _Alignas(LINE) atomic_int bar_count;   /* team_barrier: πόσοι λείπουν ακόμα */
  _Alignas(LINE) atomic_uint bar_gen;    /* team_barrier: +1 κάθε φορά που ανοίγει */
  _Alignas(LINE) atomic_int sleepers;    /* πόσοι κοιμούνται (να ξέρουμε αν θέλει ξύπνημα) */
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
                                   "walk", "gradient", "direct"};
typedef struct {
  double work[PH_N], bar[PH_N], start[PH_N], endw[PH_N];
  long long chunks[PH_N], jobs[PH_N];
} prof_t;                          /* 384 bytes: πολλαπλάσιο της γραμμής cache */
static prof_t *PROF;
static long long CALLS[PH_N];      /* πόσες φορές άρχισε κάθε φάση (1η = προθέρμανση) */
static double JOBTIME[PH_N];       /* χρόνος του αρχηγού μέσα σε δουλειές */
#define COUNTING(T) (CALLS[(T)->phase] > 1)

void prof_phase(team_t *T, int ph) { T->phase = ph; CALLS[ph]++; }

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
 * δουλειά είναι NULL (τέλος). Το seen αρχίζει από 0, την αρχική τιμή του job_gen, και όχι
 * από ό,τι διαβάσουμε τώρα: μπορεί ο αρχηγός να έχει ήδη δώσει την πρώτη δουλειά πριν
 * ξεκινήσει αυτό το thread. */
static void serve(team_t *T, int t) {
  unsigned seen = 0;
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
  team_run(T, pfor_job, &a);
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

double *team_slot(team_t *T, int t) { return T->slot + (size_t)t * 8; }
int team_size(const team_t *T) { return T->size; }

/* ---- Δημιουργία ------------------------------------------------------------------------- */

static team_t *team_new(int size, int base) {
  team_t *T = xalloc(sizeof *T);
  T->size = size;
  T->base = base;
  T->slot = xalloc((size_t)size * 8 * sizeof(double));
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
  serve(ROOT, t);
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
  s = getenv("TSNE_WAIT");
  PBARRIER = s && !strcmp(s, "pbarrier");
  s = getenv("TSNE_PIN");
  PIN = s && atoi(s);
  double us = P <= NCPU ? SPIN_US_DEFAULT : SPIN_OVER_US;   /* ο κανόνας (βλ. αρχή) */
  s = getenv("TSNE_SPIN_US");
  if (s) us = atof(s);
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
