/* pool.h (Pthreads) -- η δεξαμενή threads: ό,τι στο OpenMP κάνει για εμάς το runtime.
 *
 * Τα threads φτιάχνονται ΜΙΑ φορά, την πρώτη φορά που χρειάζονται (pthread_create
 * κοστίζει: η libgomp με νέα threads σε κάθε φωλιασμένο parallel έχανε δεκάδες ms,
 * ../prototypes/overlap_2026-11-26.txt). Μετά περιμένουν «δουλειές».
 *
 * Ομάδα (team_t): threads που δουλεύουν μαζί. Στην αρχή υπάρχει μία, με όλα τα threads,
 * και αρχηγό της (μέλος 0) το κύριο thread, που δουλεύει κι αυτό. Ο αρχηγός δίνει μια
 * δουλειά με την team_run: κάθε μέλος t τρέχει fn(t, ctx), και η team_run επιστρέφει όταν
 * τελειώσουν όλα. Οι ομάδες υπάρχουν για την επικάλυψη των δύο κλάδων (CLAUDE.md, σημείο
 * 17): εκεί κάθε κλάδος θα έχει τη δική του ομάδα, με δικό της μετρητή και barrier.
 *
 * Κάθε thread ξέρει την «τρέχουσα» ομάδα του (team_current). Οι φάσεις δουλεύουν πάνω σε
 * αυτήν, οπότε οι δηλώσεις τους στο tsne.h μένουν ίδιες με των άλλων εκδόσεων.
 *
 * Μεταβλητές περιβάλλοντος (όλες για μετρήσεις):
 *   TSNE_THREADS=<p>     πόσα threads (προεπιλογή: όσοι οι λογικοί πυρήνες)
 *   TSNE_WAIT=pbarrier   αναμονή με pthread_barrier (ύπνος αμέσως, σημείο 2α)
 *   TSNE_SPIN_US=<μs>    πόσο spin πριν τον ύπνο (σημείο 2γ)· βλ. pool.c
 *   TSNE_PIN=1           κάθε thread σε δικό του πυρήνα (σημείο 14)· βλ. pool.c
 * Με -DTSNE_PROFILE (make pthreads_prof): χρόνοι ανά thread και φάση (σημείο 16).
 */
#ifndef POOL_H
#define POOL_H
#include "tsne.h"
#include <stdint.h>

typedef struct team team_t;

/* Μια δουλειά: τρέχει σε κάθε μέλος t της ομάδας (0 = ο αρχηγός). */
typedef void (*job_fn)(int t, void *ctx);

/* Ένα κομμάτι βρόχου: οι μονάδες lo ... hi-1, από το μέλος t. Μία κλήση ανά ΚΟΜΜΑΤΙ (όχι
 * ανά γραμμή): ο υπολογισμός της γραμμής είναι inline μέσα στη συνάρτηση (kernels.h), και
 * η κλήση μέσω δείκτη κοστίζει μία φορά ανά ~2 μs δουλειάς (σημείο 15). */
typedef void (*chunk_fn)(int64_t lo, int64_t hi, int t, void *ctx);

team_t *team_current(void);     /* η ομάδα του thread που καλεί */
int team_size(const team_t *T);

/* Πόσα threads μπορεί να έχει τώρα μια par_for της ομάδας: τα μέλη, και στην επικάλυψη και τους
 * βοηθούς της άλλης ομάδας αν εκείνη τελείωσε. Για αποφάσεις που εξαρτώνται από το p (κανόνας της
 * συμμετρικοποίησης)· τα μπλοκ ανά thread θέλουν πάντα το team_size. */
int team_reach(team_t *T);

/* Ο αρχηγός δίνει τη δουλειά· επιστρέφει όταν την τελειώσουν όλα τα μέλη. */
void team_run(team_t *T, job_fn fn, void *ctx);

/* Μέσα σε δουλειά: κανείς δεν προχωρά πριν φτάσουν εδώ όλα τα μέλη. */
void team_barrier(team_t *T, int t);

/* Δυναμικό μοίρασμα: κομμάτια των `chunk` μονάδων από κοινό atomic μετρητή, σε όποιο μέλος
 * είναι ελεύθερο (το dynamic του OpenMP, σημείο 3γ). fence = 1: κάθε μέλος κάνει
 * _mm_sfence() στο τέλος (μετά από non-temporal εγγραφές, kernels.h). */
void par_for(team_t *T, int64_t n, int64_t chunk, chunk_fn fn, void *ctx, int fence);

/* Ίσα μπλοκ: το μέλος t παίρνει τις μονάδες n*t/p ... n*(t+1)/p - 1 (για βρόχους όπου
 * κάθε μονάδα κοστίζει το ίδιο). */
void par_static(team_t *T, int64_t n, chunk_fn fn, void *ctx);

/* Μια θέση 8 doubles ανά thread, σε δική της γραμμή cache (64 bytes): εκεί αφήνει κάθε μέλος
 * τα μερικά του αθροίσματα (Z, min/max), και ο αρχηγός τα προσθέτει με τη σειρά 0, 1, ...
 * Κανένα atomic, κανένα false sharing (σημείο 5). team_slot(T, t): η θέση του μέλους t·
 * team_slot_at(T, g), g = 0 ... team_nslots(T)-1: όλες οι θέσεις, και των βοηθών (επικάλυψη). */
double *team_slot(team_t *T, int t);
double *team_slot_at(team_t *T, int g);
int team_nslots(const team_t *T);

/* Επικάλυψη (σημείο 17): τα threads 0 ... k-1 τρέχουν fnA(ctx) ως μία ομάδα και τα k ... P-1
 * fnB(ctx) ως άλλη, ταυτόχρονα· όποια τελειώσει πρώτη βοηθά την άλλη στις par_for της.
 * Καλείται από το κύριο thread, έξω από δουλειά. Με 1 thread: fnA και μετά fnB. */
void team_split_run(int k, void (*fnA)(void *), void (*fnB)(void *), void *ctx);

/* ---- Μέτρηση ανά thread (σημείο 16), μόνο με -DTSNE_PROFILE -------------------------- */
enum { PH_COND, PH_SYM, PH_ATTR, PH_BUILD, PH_CENTERS, PH_WALK, PH_GRAD, PH_DIRECT, PH_SPLIT, PH_N };
#ifdef TSNE_PROFILE
void prof_phase(team_t *T, int ph);   /* «οι επόμενες δουλειές ανήκουν στη φάση ph» */
#define PROF_PHASE(T, ph) prof_phase((T), (ph))
#else
#define PROF_PHASE(T, ph) ((void)0)
#endif

#endif
