/* bh.h -- Barnes-Hut: ο υπολογισμός για ΕΝΑ σημείο, ο ίδιος σε όλες τις
 * εκδόσεις και για τα δύο δέντρα, μαζί με τα κομμάτια που χρησιμοποιούν και οι
 * δύο κατασκευές. static inline για τον ίδιο λόγο όπως στο kernels.h. Για τη
 * διάταξη του δέντρου (quads) βλ. tsne.h.
 *
 * Το walk ελέγχει και τα τέσσερα παιδιά ενός κελιού μαζί, με εντολές AVX2.
 * Πώς διαβάζονται: __m256d είναι ένας καταχωρητής με 4 doubles («λωρίδες»), και
 * κάθε _mm256_xxx_pd κάνει την ίδια πράξη και στις 4 λωρίδες. Μετρημένο: δύο
 * φορές ταχύτερο από τον έλεγχο ένα-ένα, και σειριακά και με 16 threads.
 */
#ifndef BH_H
#define BH_H
#include "tsne.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>

#ifndef __AVX2__
#error "the walk needs AVX2: build with -march=native on an x86-64 CPU that has it"
#endif

/* Τι έχει μαζέψει ένα σημείο: η άπωση πριν διαιρεθεί με Z, και το μερίδιό του
 * στο Z. */
typedef struct { double fx, fy, z; } bh_sum_t;

/* ---- Γεωμετρία ---------------------------------------------------------- */

/* Το μικρότερο τετράγωνο [x0, x0+side] x [y0, y0+side] που περιέχει τα σημεία.
 * Τετράγωνο και όχι ορθογώνιο, ώστε κάθε κελί να χωρίζεται σε 4 ίσα τετράγωνα. */
static inline void bounding_square(const double *Y, int64_t n,
                                   double *x0, double *y0, double *side) {
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int64_t i = 1; i < n; i++) {
    double x = Y[2 * i], y = Y[2 * i + 1];
    if (x < xmin) xmin = x;
    if (x > xmax) xmax = x;
    if (y < ymin) ymin = y;
    if (y > ymax) ymax = y;
  }
  double s = fmax(xmax - xmin, ymax - ymin);
  *x0 = xmin; *y0 = ymin;
  *side = s > 0.0 ? s : 1.0;     /* όλα τα σημεία στην ίδια θέση: όχι πλευρά 0 */
}

/* «Αραιώνει» τα bits ενός αριθμού: το bit b πάει στη θέση 2b, με μηδενικά
 * ανάμεσα (π.χ. 1011 -> 01 00 01 01). Αντί για βρόχο ανά bit, σε κάθε βήμα
 * μετακινεί τα μισά bits και η μάσκα κρατά όσα είναι στη σωστή θέση: πρώτα
 * μπλοκ των 16 bits, μετά των 8, 4, 2 και 1. (v < 2^32)                      */
static inline uint64_t spread_bits(uint64_t v) {
  v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
  v = (v | (v << 8))  & 0x00FF00FF00FF00FFull;
  v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0Full;
  v = (v | (v << 2))  & 0x3333333333333333ull;
  v = (v | (v << 1))  & 0x5555555555555555ull;
  return v;
}

/* Το κλειδί Morton ενός σημείου: βάζουμε πάνω στο τετράγωνο ένα πλέγμα
 * (gmax+1) x (gmax+1), βρίσκουμε τη στήλη ix και τη γραμμή iy του σημείου
 * (scale = (gmax+1) / side), και πλέκουμε τα bits τους εναλλάξ.
 *
 * Γιατί αυτό είναι χρήσιμο: κάθε ζευγάρι bits, από πάνω προς τα κάτω, λέει σε
 * ποιο από τα 4 τεταρτημόρια πέφτει το σημείο στο επόμενο επίπεδο. Άρα τα πρώτα
 * 2l bits του κλειδιού ΕΙΝΑΙ το όνομα του κελιού του στο επίπεδο l, και αν
 * ταξινομήσουμε τα κλειδιά, τα σημεία κάθε κελιού (σε κάθε επίπεδο!) γίνονται
 * συνεχόμενα. Το quadtree βγαίνει έτσι από μία ταξινόμηση.                   */
static inline uint64_t morton_key(double x, double y, double x0, double y0,
                                  double scale, int64_t gmax) {
  int64_t ix = (int64_t)((x - x0) * scale);
  int64_t iy = (int64_t)((y - y0) * scale);
  if (ix > gmax) ix = gmax;       /* τα σημεία ακριβώς πάνω στη δεξιά και στην */
  if (iy > gmax) iy = gmax;       /* πάνω πλευρά θα έβγαιναν ένα κελί έξω      */
  return spread_bits((uint64_t)ix) | (spread_bits((uint64_t)iy) << 1);
}

/* Το κριτήριο του Barnes-Hut: ένα κελί είναι αρκετά μακριά όταν r / d < θ, με r
 * τη διαγώνιο του κελιού και d την απόσταση του σημείου από το κέντρο μάζας.
 * Υψώνοντας στο τετράγωνο: d^2 > r^2 / θ^2. Το δεξί μέλος εξαρτάται μόνο από το
 * επίπεδο (στο επίπεδο l η πλευρά είναι s = side / 2^l και r^2 = 2 s^2), οπότε
 * το υπολογίζουμε μία φορά ανά επίπεδο: open2[l]. Έτσι το walk δεν κάνει ούτε
 * ρίζα ούτε διαίρεση για τον έλεγχο.
 * θ = 0 δίνει άπειρο: κανένα κελί δεν γίνεται δεκτό, δηλαδή το ακριβές άθροισμα. */
static inline void open_distances(double side, double theta, int levels, double *open2) {
  for (int l = 0; l <= levels; l++) {
    double s = side / (double)((int64_t)1 << l);
    open2[l] = 2.0 * s * s / (theta * theta);
  }
}

/* Το κέντρο μάζας ενός κελιού από τα τέσσερα παιδιά του (όλα στο quad Q): ο
 * μέσος όρος των κέντρων τους, ζυγισμένος με το πλήθος των σημείων τους.
 * Ένα άδειο παιδί έχει count 0, άρα δεν συνεισφέρει. */
static inline void merge_children(const bhquad_t *Q, int32_t *count, double *cx, double *cy) {
  int32_t c = Q->count[0] + Q->count[1] + Q->count[2] + Q->count[3];
  double sx = 0.0, sy = 0.0;
  for (int k = 0; k < 4; k++) {
    sx += (double)Q->count[k] * Q->cx[k];
    sy += (double)Q->count[k] * Q->cy[k];
  }
  *count = c;
  *cx = c > 0 ? sx / (double)c : 0.0;
  *cy = c > 0 ? sy / (double)c : 0.0;
}

/* Το κέντρο μάζας των σημείων lo ... lo+count-1 (για τα φύλλα). */
static inline void center_of_points(const double *xs, const double *ys, int64_t lo,
                                    int64_t count, double *cx, double *cy) {
  double sx = 0.0, sy = 0.0;
  for (int64_t p = lo; p < lo + count; p++) { sx += xs[p]; sy += ys[p]; }
  *cx = count > 0 ? sx / (double)count : 0.0;
  *cy = count > 0 ? sy / (double)count : 0.0;
}

/* ---- Το walk για ένα σημείο --------------------------------------------- */

/* Πόσα quads μπορεί να περιμένουν στη στοίβα: κάθε φορά βγάζουμε ένα και
 * βάζουμε το πολύ τέσσερα, δηλαδή +3 ανά επίπεδο. Για βάθος D <= 31:
 * 3 x 31 + 4 = 97, οπότε τα 128 αρκούν πάντα. */
#define BH_STACK 128

/* Μάσκες για την ουρά μιας τετράδας: διαβάζοντας 4 τιμές από τη θέση
 * BH_TAIL + 4 - r παίρνουμε «όλα άσοι» στις πρώτες r λωρίδες και μηδέν στις
 * υπόλοιπες. */
static const int64_t BH_TAIL[8] = {-1, -1, -1, -1, 0, 0, 0, 0};

/* Αθροίζει απευθείας τα σημεία st ... st+cnt-1, τέσσερα τη φορά: κάθε λωρίδα
 * παίρνει ένα σημείο. Αν το cnt δεν είναι πολλαπλάσιο του 4, η τελευταία τετράδα
 * διαβάζει και σημεία που δεν ανήκουν στο φύλλο (ή τα 4 μηδενικά στο τέλος των
 * xs, ys). Η μάσκα μηδενίζει το q τους, οπότε δεν προσθέτουν τίποτα. Έτσι δεν
 * χρειάζεται ξεχωριστός βρόχος για τα 1-3 σημεία που περισσεύουν. */
static inline void bh_add_points4(__m256d *fx, __m256d *fy, __m256d *z,
                                  __m256d xi, __m256d yi,
                                  const double *xs, const double *ys, int64_t st, int64_t cnt) {
  const __m256d one = _mm256_set1_pd(1.0);
  for (int64_t k = st; k < st + cnt; k += 4) {
    __m256d dx = _mm256_sub_pd(xi, _mm256_loadu_pd(xs + k));
    __m256d dy = _mm256_sub_pd(yi, _mm256_loadu_pd(ys + k));
    __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
    __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));   /* (1 + d^2)^-1 */
    int64_t left = st + cnt - k;
    if (left < 4)
      q = _mm256_and_pd(q, _mm256_castsi256_pd(
                               _mm256_loadu_si256((const __m256i *)(BH_TAIL + 4 - left))));
    __m256d q2 = _mm256_mul_pd(q, q);
    *z = _mm256_add_pd(*z, q);
    *fx = _mm256_add_pd(*fx, _mm256_mul_pd(q2, dx));
    *fy = _mm256_add_pd(*fy, _mm256_mul_pd(q2, dy));
  }
}

/* Το άθροισμα των τεσσάρων λωρίδων ενός καταχωρητή. */
static inline double bh_hsum(__m256d v) {
  double t[4];
  _mm256_storeu_pd(t, v);
  return (t[0] + t[1]) + (t[2] + t[3]);
}

/* Το walk για το σημείο i (στη σειρά Morton). Κατεβαίνει το δέντρο με δική του
 * στοίβα αντί για αναδρομή: χωρίς κλήσεις συναρτήσεων, τα μερικά αθροίσματα
 * μένουν σε καταχωρητές σε όλη τη διάρκεια. Κάθε λωρίδα των
 * fx, fy, z μαζεύει το δικό της μερικό άθροισμα· προστίθενται στο τέλος. */
static inline bh_sum_t bh_point(const bhtree_t *B, const double *open2, int64_t i) {
  const __m256d xi = _mm256_set1_pd(B->xs[i]), yi = _mm256_set1_pd(B->ys[i]);
  const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
  __m256d fx = zero, fy = zero, z = zero;

  if (B->root_leaf) {
    /* Πολύ λίγα σημεία: δεν υπάρχουν quads, άθροισε τα πάντα. */
    bh_add_points4(&fx, &fy, &z, xi, yi, B->xs, B->ys, 0, B->n);
  } else {
    int32_t stack[BH_STACK];     /* τα quads που μένουν να επισκεφτούμε */
    int top = 0;
    stack[top++] = 0;            /* ξεκινάμε από τα παιδιά της ρίζας */
    while (top > 0) {
      const bhquad_t *Q = &B->quad[stack[--top]];

      /* 1. Η απόσταση από τα κέντρα μάζας και των τεσσάρων παιδιών μαζί. */
      __m256d dx = _mm256_sub_pd(xi, _mm256_load_pd(Q->cx));
      __m256d dy = _mm256_sub_pd(yi, _mm256_load_pd(Q->cy));
      __m256d d2 = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
      __m256d N = _mm256_cvtepi32_pd(_mm_load_si128((const __m128i *)Q->count));

      /* 2. Ποια είναι αρκετά μακριά. Η σύγκριση δίνει μάσκα: «όλα άσοι» στις
       *    λωρίδες όπου ισχύει, μηδέν στις άλλες. */
      __m256d far = _mm256_cmp_pd(d2, _mm256_set1_pd(open2[Q->level]), _CMP_GT_OQ);

      /* 3. Τα μακρινά δρουν σαν ένα σώμα το καθένα: N (1+d^2)^-1 στο z και
       *    N (1+d^2)^-2 (y_i - y_κελιού) στη δύναμη. Δεν έχουμε if: το N των
       *    υπόλοιπων γίνεται 0 με τη μάσκα (and), άρα προσθέτουν μηδέν. Το
       *    αν ένα παιδί είναι μακριά δεν προβλέπεται εύκολα, και μια διακλάδωση
       *    που μαντεύεται λάθος κοστίζει συνήθως περισσότερο από τις πράξεις. */
      __m256d q = _mm256_div_pd(one, _mm256_add_pd(one, d2));
      __m256d Nq = _mm256_mul_pd(_mm256_and_pd(N, far), q);
      __m256d f = _mm256_mul_pd(Nq, q);
      z = _mm256_add_pd(z, Nq);
      fx = _mm256_add_pd(fx, _mm256_mul_pd(f, dx));
      fy = _mm256_add_pd(fy, _mm256_mul_pd(f, dy));

      /* 4. Τα κοντινά και μη άδεια παιδιά: το movemask μαζεύει το πρόσημο κάθε
       *    λωρίδας σε έναν ακέραιο 4 bits, ένα bit ανά παιδί. */
      int near = _mm256_movemask_pd(_mm256_andnot_pd(far, _mm256_cmp_pd(N, zero, _CMP_GT_OQ)));
      while (near) {
        int c = __builtin_ctz(near);             /* η θέση του χαμηλότερου άσου */
        near &= near - 1;                        /* σβήνει αυτόν τον άσο */
        if (Q->next[c] >= 0) stack[top++] = Q->next[c];          /* άνοιξέ το */
        else bh_add_points4(&fx, &fy, &z, xi, yi, B->xs, B->ys,   /* φύλλο: απευθείας */
                            Q->start[c], Q->count[c]);
      }
    }
  }
  /* Το ίδιο το σημείο i αθροίστηκε μία φορά, μέσα στο φύλλο του: απόσταση 0,
   * άρα δύναμη 0 και ακριβώς 1 στο z. Αντί να το εξαιρούμε με έναν έλεγχο σε
   * κάθε αλληλεπίδραση, αφαιρούμε το 1 στο τέλος. Σημεία ΑΛΛΑ στην ίδια θέση
   * σωστά μετράνε 1 το καθένα. */
  return (bh_sum_t){bh_hsum(fx), bh_hsum(fy), bh_hsum(z) - 1.0};
}

/* ---- Το ακριβές άθροισμα: το σημείο i με τα σημεία k > i ---------------- *
 * Κάθε ζεύγος μία φορά: επιστρέφει ό,τι παίρνει το i από τα σημεία k στο [k0, k1),
 * και δίνει στο καθένα την αντίθετη δύναμη (δράση-αντίδραση: gx[k], gy[k] -= ...).
 * Το z μετρά κάθε ζεύγος μία φορά, άρα το Z είναι το διπλάσιο του αθροίσματος.
 *
 * Συντεταγμένες σε δύο πίνακες x[], y[] και όχι σε ζεύγη, ώστε ο compiler να
 * παίρνει 4 διαδοχικά x με μία ανάγνωση. Το `omp simd` του λέει δύο πράγματα που
 * δεν μπορεί να συμπεράνει μόνος του: ότι επιτρέπεται να αλλάξει τη σειρά των
 * προσθέσεων (reduction), και ότι οι επαναλήψεις είναι ανεξάρτητες (κάθε k γράφει
 * δικό του gx[k], που δεν επικαλύπτεται με τα x, y).                         */
static inline bh_sum_t direct_pairs_range(int64_t i, int64_t k0, int64_t k1, const double *x,
                                          const double *y, double *gx, double *gy) {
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

/* ---- Το ακριβές άθροισμα σε μπλοκ (tiling) --------------------------------- *
 * Γιατί: η γραμμή i περνά όλα τα k > i και ξαναγράφει gx[k], gy[k]: 32 bytes ανά k
 * (x, y, gx, gy). Όταν 32n δεν χωράνε στην L2 (512 KB εδώ: n > ~16.000), κάθε γραμμή
 * τα φέρνει ξανά από την L3, και με πολλά threads η L3 δεν φτάνει για όλους (k49,
 * OpenMP: 101 ms στα 8 threads, όσο στα 4).
 * Τι αλλάζει: μπλοκ DIRECT_ROWS = 64 γραμμών· τα k σε κομμάτια των C σημείων, και
 * ΟΛΕΣ οι 64 γραμμές περνούν κάθε κομμάτι πριν πάμε στο επόμενο. Το κομμάτι (32C bytes)
 * μένει στην L1, άρα από την L2/L3 έρχεται μία φορά ανά 64 γραμμές αντί για μία ανά
 * γραμμή. Ίδιες πράξεις, άλλη σειρά προσθέσεων (F_rep, Z αλλάζουν στο ~1e-14).
 * Παράδειγμα, C = 256: η γραμμή 0 κάνει k = 1..256, μετά η γραμμή 1 k = 2..256, ...,
 * η 63 k = 64..256· μετά όλες μαζί το k = 257..512, κ.ο.κ.
 *
 * C = L1 / 128 (το κομμάτι = ¼ της L1, 256 σημεία στα 32 KB): πρωτότυπο
 * (../prototypes/direct_tiled.c, k49): 256 ≈ 512 σε κάθε p, ≥ 1024 πιο αργά.
 * TSNE_DIRECT_TILE=<C> για μετρήσεις· 0 = χωρίς tiling (ολόκληρες γραμμές, ο παλιός τρόπος).
 *
 * Μέτρηση (27/11, results/timings/direct_tile_2026-11-27*, όλες οι εκδόσεις, p = 1-16): k49
 * (n = 38.547), 15 threads: OpenMP 87 -> 49, Cilk 74 -> 49, Pthreads 90 -> 46 ms· 1 thread -3 έως -7%.
 * Πουθενά πιο αργό πέρα από τον θόρυβο. Το κόστος του: κάθε γραμμή κάνει ~n/C αθροίσματα (fx, fy,
 * z) αντί για ένα· όπου τα δεδομένα χωράνε ήδη στην L2 (n <= 16.000) και με 1-2 threads, στον gcc
 * αυτό φαίνεται: +1-4% (διάμεσος 12 γύρων, ≤ 1,1 ms), ενώ στον clang (Cilk) ακόμα και εκεί κερδίζει. */
#define DIRECT_ROWS 64

static inline int64_t direct_tile(int64_t n) {
  const char *e = getenv("TSNE_DIRECT_TILE");
  if (e) {
    int64_t c = atoll(e);
    return c > 0 ? c : n;                 /* 0: ένα κομμάτι όσο όλη η γραμμή */
  }
  long l1 = sysconf(_SC_LEVEL1_DCACHE_SIZE);
  if (l1 <= 0) l1 = 32L << 10;            /* άγνωστη: 32 KB */
  int64_t c = l1 / 128;
  return c < 16 ? 16 : c;
}

/* Οι γραμμές [lo, hi) με όλα τα k > i, σε μπλοκ των DIRECT_ROWS γραμμών και κομμάτια
 * των C σημείων. Προσθέτει τις δυνάμεις στα gx, gy (και των ίδιων των γραμμών: ό,τι
 * παίρνει η i από τα k > i) και επιστρέφει το άθροισμα του z. Κάθε thread δικά του gx, gy. */
static inline double direct_pairs_block(int64_t lo, int64_t hi, int64_t C, const double *x,
                                        const double *y, int64_t n, double *gx, double *gy) {
  double z = 0.0;
  for (int64_t b = lo; b < hi; b += DIRECT_ROWS) {
    int64_t e = b + DIRECT_ROWS < hi ? b + DIRECT_ROWS : hi;
    double fx[DIRECT_ROWS] = {0}, fy[DIRECT_ROWS] = {0};
    for (int64_t k0 = b + 1; k0 < n; k0 += C) {
      int64_t k1 = k0 + C < n ? k0 + C : n;
      /* i + 1 < k1: οι επόμενες γραμμές δεν έχουν κανένα k > i σε αυτό το κομμάτι. */
      for (int64_t i = b; i < e && i + 1 < k1; i++) {
        int64_t ks = i + 1 > k0 ? i + 1 : k0;
        bh_sum_t s = direct_pairs_range(i, ks, k1, x, y, gx, gy);
        fx[i - b] += s.fx;
        fy[i - b] += s.fy;
        z += s.z;
      }
    }
    /* += και όχι =: στο gx[i] έχουν ήδη γράψει οι γραμμές πριν από την i. */
    for (int64_t i = b; i < e; i++) { gx[i] += fx[i - b]; gy[i] += fy[i - b]; }
  }
  return z;
}

#endif
