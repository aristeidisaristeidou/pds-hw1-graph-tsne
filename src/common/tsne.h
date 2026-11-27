/* tsne.h -- ό,τι μοιράζονται οι τέσσερις εκδόσεις (seq, openmp, cilk, pthreads).
 *
 * Η ιδέα της οργάνωσης: ο υπολογισμός για ΜΙΑ γραμμή ή για ΕΝΑ σημείο γράφεται
 * μία φορά (kernels.h, bh.h). Κάθε έκδοση γράφει μόνο τους βρόχους γύρω του,
 * δηλαδή ποιο thread παίρνει ποιες γραμμές. Έτσι οι τέσσερις εκδόσεις κάνουν
 * τις ίδιες πράξεις και διαφέρουν μόνο στον παραλληλισμό.
 */
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>

/* Το γράφημα, αποθηκευμένο ανά γραμμές (CSR).
 *
 * Οι γείτονες του κόμβου i είναι τα idx[k], με βάρη val[k], για
 * k = ptr[i] ... ptr[i+1]-1, ταξινομημένοι κατά αύξοντα αριθμό.
 * Το αρχείο δίνει τον W ανά στήλες, αλλά ο W είναι συμμετρικός, οπότε η στήλη
 * j είναι και η γραμμή j: τον διαβάζουμε όπως είναι, χωρίς μετατροπή.
 *
 * Οι δείκτες idx είναι 32-bit και όχι 64-bit: οι βρόχοι πάνω στα μη μηδενικά
 * περιορίζονται από τη μνήμη, και έτσι μεταφέρουν τα μισά bytes για δείκτες.
 *
 * Κάθε πίνακας «μεγέθους nnz» (cond, P) έχει την ίδια σειρά με το val: η θέση k
 * της γραμμής i, με j = idx[k], αφορά το ζεύγος (i, j). Οι πίνακες 2 x n
 * (Y, Fattr, ...) έχουν το σημείο i στις θέσεις [2*i] (x) και [2*i+1] (y).   */
typedef struct {
  int64_t n, nnz;
  int64_t *ptr;   /* n + 1 */
  int32_t *idx;   /* nnz   */
  double  *val;   /* nnz   */
} csr_t;

/* ---- Φάση 1: από τον W στον P (src/<έκδοση>/pmatrix.c) ------------------ */

/* Βήμα 1, κάθε γραμμή μόνη της:
 *   beta : n,   η τοπική κλίμακα β_i (0 όπου η γραμμή είναι ομοιόμορφη)
 *   cond : nnz, cond[k] = p_{j|i}, ΜΟΝΟ στις γραμμές που δεν είναι ομοιόμορφες
 *   unif : n,   1/d_i όπου η γραμμή i είναι ομοιόμορφη, 0 αλλού
 * Το unif[i] παίζει διπλό ρόλο: είναι η τιμή της ομοιόμορφης γραμμής, και
 * συγχρόνως η σημαία «είναι ομοιόμορφη» (διαφορετικό από 0).                 */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif);

/* Βήμα 2: P[k] = (p_{j|i} + p_{i|j}) / (2n). Το άθροισμα όλου του P είναι 1. */
void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P);

/* Βήμα 2 και φάση 2 σε ένα πέρασμα (επιλογή -fuse): ο ίδιος P με τη symmetrize και το
 * ίδιο Fattr με την compute_attraction, ίδια bit προς bit. Βλ. kernels.h. Ο κανόνας
 * fuse_pays (kernels.h) αποφασίζει αν αξίζει· αν όχι, symmetrize + compute_attraction
 * (ίδιο αποτέλεσμα, και ο χρόνος των δύο μετριέται μαζί, στο "P: symmetrize"). */
void symmetrize_attract(const csr_t *G, const double *cond, const double *unif, double *P,
                        const double *Y, double *Fattr);

/* Η διχοτόμηση για μία μη ομοιόμορφη γραμμή (src/common/bisect.c, το μόνο
 * αρχείο που μεταγλωττίζεται με -ffast-math). w: τα d βάρη της γραμμής, wmax:
 * το μέγιστό τους, target: η εντροπία που θέλουμε. Γράφει στο c τις d
 * πιθανότητες p_{j|i} και επιστρέφει το β.                                   */
double bisect_row(const double *w, int64_t d, double wmax, double target, double *c);

/* ---- Φάση 2: η έλξη (src/<έκδοση>/attraction.c) ------------------------- */

/* Fattr : 2n,  F_i = άθροισμα στους γείτονες j του
 *                    p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j)                 */
void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr);

/* ---- Φάσεις 3-5: η άπωση, με quadtree και Barnes-Hut ---------------------
 *
 * Έχουμε δύο δέντρα, για σύγκριση. Αποθηκεύονται με τον ίδιο τρόπο, οπότε το
 * ίδιο walk δουλεύει και για τα δύο (src/<έκδοση>/walk.c· ο υπολογισμός για
 * ένα σημείο είναι στο bh.h).
 *
 * Σειρά των σημείων: και τα δύο δέντρα βάζουν τα σημεία σε σειρά Morton, στους
 * πίνακες xs, ys (το σημείο p της νέας σειράς είναι το αρχικό σημείο perm[p]).
 * Αυτό δίνει δύο πράγματα: τα σημεία κάθε κελιού είναι συνεχόμενα στη μνήμη
 * (αρκεί να θυμόμαστε start και count), και σημεία κοντά στο επίπεδο είναι
 * κοντά και στη μνήμη.
 *
 * Το δέντρο είναι ένας πίνακας από QUADS (τετράδες). Ένα quad κρατά μαζί τα
 * ΤΕΣΣΕΡΑ ΠΑΙΔΙΑ ενός κελιού, όχι ένα κελί. Γιατί: το walk, όταν ανοίγει ένα
 * κελί, πρέπει να ελέγξει και τα τέσσερα παιδιά του. Αν είναι δίπλα-δίπλα, τα
 * ελέγχει όλα με μία εντολή AVX2. Το quad 0 κρατά τα παιδιά της ρίζας.
 * Για κάθε παιδί: next = ο αριθμός του quad με τα δικά του παιδιά, ή -1 αν δεν
 * ανοίγει άλλο και τα σημεία του αθροίζονται ένα-ένα.
 *
 * Φάσεις:  build   = ταξινόμηση των σημείων και διάταξη των quads   (φάση 3)
 *          centers = κέντρο μάζας κάθε παιδιού                      (φάση 4)
 *          walk    = Frep (2n, στην αρχική σειρά, διαιρεμένο με Z) και Z (φάση 5)
 * Ένα δέντρο ξεκινά με όλα μηδέν ({0}). Η πρώτη κατασκευή δεσμεύει μνήμη, οι
 * επόμενες την ξαναχρησιμοποιούν, όπως θα έκαναν οι επαναλήψεις του t-SNE.   */

typedef struct {
  double cx[4], cy[4];   /* τα κέντρα μάζας των τεσσάρων παιδιών             */
  int32_t count[4];      /* πόσα σημεία έχει το καθένα (0: άδειο παιδί)      */
  int32_t start[4];      /* το πρώτο σημείο του καθενός στους xs, ys         */
  int32_t next[4];       /* το quad με τα παιδιά του· -1: άθροισε απευθείας  */
  int32_t level;         /* το επίπεδο των τεσσάρων παιδιών (η ρίζα: 0)      */
  int32_t pad[3];        /* συμπλήρωμα ως τα 128 bytes: ακριβώς δύο γραμμές
                          * cache, ώστε ένα quad να μην πιάνει ποτέ τρεις    */
} bhquad_t;

/* Ό,τι χρειάζεται το walk, όποιο κι αν είναι το δέντρο. */
typedef struct {
  int64_t n;
  int levels;            /* το βαθύτερο επίπεδο που μπορεί να έχει ένα quad  */
  int root_leaf;         /* 1: τόσο λίγα σημεία που η ρίζα δεν σπάει καθόλου */
  double x0, y0, side;   /* το τετράγωνο που περιέχει όλα τα σημεία          */
  bhquad_t *quad;
  int64_t nquad;
  double *xs, *ys;       /* n + 4: τα σημεία σε σειρά Morton, και 4 μηδενικά
                          * στο τέλος, γιατί η AVX2 διαβάζει 4 τη φορά και
                          * μπορεί να περάσει λίγο το τελευταίο σημείο       */
  int32_t *perm;         /* n */
} bhtree_t;

/* Φάση 5 (src/<έκδοση>/walk.c). */
void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z);

/* Δέντρο σταθερού βάθους: πλήρες δέντρο ως ένα πλέγμα 2^L x 2^L φύλλων (L >= 1).
 * Επειδή είναι πλήρες, οι θέσεις βγαίνουν με τύπο, χωρίς δείκτες: το επίπεδο l
 * αρχίζει στο κελί (4^l - 1)/3 και τα παιδιά του κελιού g είναι τα 4g+1 ... 4g+4,
 * που αποθηκεύονται στο quad g. Ένα παιδί με το πολύ m σημεία αθροίζεται
 * απευθείας αντί να ανοίξει («πρόωρη διακοπή»).                             */
typedef struct {
  bhtree_t bh;
  int L, m;
  uint32_t *leaf_of;     /* n, πρόχειρος: σε ποιο φύλλο πέφτει κάθε σημείο */
} ftree_t;

void ftree_build(ftree_t *T, const double *Y, int64_t n, int L, int m);
void ftree_centers(ftree_t *T);
void ftree_free(ftree_t *T);

/* Adaptive δέντρο: ένα κελί σπάει μόνο όσο έχει πάνω από m σημεία και δεν έχει
 * φτάσει στο επίπεδο D. Το όριο D είναι απαραίτητο: σημεία στην ίδια ακριβώς
 * θέση (υπάρχουν πολλά στα δεδομένα) δεν χωρίζονται ποτέ, και χωρίς όριο το
 * σπάσιμο δεν θα τελείωνε. Αποθηκεύονται μόνο τα κελιά που υπάρχουν. Τα quads
 * φτιάχνονται επίπεδο προς επίπεδο, άρα τα παιδιά ενός quad βρίσκονται πάντα
 * μετά από αυτό στον πίνακα.                                                */
typedef struct {
  bhtree_t bh;
  int m, D;
  int64_t capacity;      /* για πόσα quads έχει δεσμευτεί μνήμη */
  uint64_t *kbuf[2];     /* n το καθένα, πρόχειρα: κλειδιά Morton (radix sort) */
  int32_t *ibuf[2];      /* n το καθένα, πρόχειρα: τα σημεία που ταξινομούνται */
  const uint64_t *key;   /* n: τα ταξινομημένα κλειδιά (δείχνει σε ένα kbuf) */
  /* Πρόχειροι πίνακες μόνο των παράλληλων εκδόσεων (στο seq μένουν 0): */
  int64_t *hist;         /* threads x 2048: ένα ιστόγραμμα radix ανά thread */
  int hist_threads;      /* για πόσα threads έχει δεσμευτεί το hist */
  int32_t *split;        /* ανά quad ενός επιπέδου: πού θα μπουν τα νέα του quads */
  int64_t split_cap;
  int nlev;              /* πόσα επίπεδα έχουν quads· τα quads του επιπέδου */
  int64_t lev[33];       /* l+1 είναι τα lev[l] ... lev[l+1]-1              */
} atree_t;

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D);
void atree_centers(atree_t *T);
void atree_free(atree_t *T);

/* Μόνο στα Pthreads και στο Cilk (src/{pthreads,cilk}/overlap.c, επιλογή -overlap του driver):
 * οι δύο κλάδοι, P + έλξη και δέντρο + walk, ταυτόχρονα. t: 6 χρόνοι (s), β, συμμ., έλξη, κατασκευή, κέντρα, walk,
 * ο καθένας μέσα στον κλάδο του. Το gradient το κάνει μετά ο driver. */
#ifdef TSNE_HAVE_OVERLAP
void overlap_run(const csr_t *G, double u, double *beta, double *cond, double *unif, double *P,
                 const double *Y, double *Fattr, atree_t *at, int m, int D, double theta,
                 double *Frep, double *Z, int fuse, double *t);
#endif

/* ---- Η ακριβής άπωση, O(n^2) (src/<έκδοση>/direct.c) ----------------------
 * Frep (2n, διαιρεμένο με Z) και Z, κάθε ζεύγος σημείων μία φορά.           */
void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z);

/* ---- Βήμα 4: το gradient (src/<έκδοση>/gradient.c) ------------------------
 * grad : 2n,  4 (Fattr - Frep)                                              */
void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad);

/* ---- Αποθήκευση (src/common/output.c) -------------------------------------
 * Γράφει <dir>/<graph>.beta.bin (n doubles), .Fattr.bin και .Frep.bin (2n
 * doubles το καθένα) και <graph>.Z.txt. Τα .bin είναι οι doubles όπως είναι στη
 * μνήμη, χωρίς μορφοποίηση. Επιστρέφει 0 αν όλα πήγαν καλά.                 */
int save_outputs(const char *dir, const char *base, int64_t n, const double *beta,
                 const double *Fattr, const double *Frep, double Z);

/* ---- Έλεγχοι και χρόνος (src/common/check.c) ------------------------------ */

/* Ελέγχει ό,τι θεωρεί δεδομένο ο κώδικας για τον W: δείκτες μέσα στα όρια και
 * ταξινομημένοι σε κάθε γραμμή, χωρίς διαγώνιο, θετικά βάρη, συμμετρικός.
 * Αν βρει πρόβλημα, το τυπώνει και σταματά. Δεν χρονομετρείται.             */
void check_graph(const csr_t *G);

/* max_k |a[k] - b[k]| */
double max_abs_diff(const double *a, const double *b, int64_t len);

/* max_k |x[k] - ref[k]| / max_k |ref[k]|: το σφάλμα όπως το ορίζει η εκφώνηση */
double rel_max_err(const double *x, const double *ref, int64_t len);

/* Το άθροισμα του P (πρέπει να είναι 1) και το max |p_ij - p_ji| (πρέπει 0). */
void check_P(const csr_t *G, const double *P, double *sum, double *asym);

/* Ώρα σε δευτερόλεπτα (πραγματικός χρόνος, όχι χρόνος CPU). */
double now(void);

#endif
