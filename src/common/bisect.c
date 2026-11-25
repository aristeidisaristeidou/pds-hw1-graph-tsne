/* bisect.c -- φάση 1: το β μιας μη ομοιόμορφης γραμμής, με διχοτόμηση.
 *
 * Μόνο αυτό το αρχείο μεταγλωττίζεται με -ffast-math (βλ. Makefile). Η σημαία
 * επιτρέπει στον compiler να υπολογίζει exp και log για 4 στοιχεία μαζί (AVX2),
 * και η διχοτόμηση γίνεται 2,2 φορές ταχύτερη στο k49_norm_10NN με τα ίδια β.
 * Το τίμημα: με -ffast-math ο compiler θεωρεί ότι δεν υπάρχουν άπειρα, οπότε
 * δεν μπορούμε να ξεκινήσουμε με «hi = άπειρο». Γι' αυτό υπάρχει η σημαία
 * `bracketed` παρακάτω. Και γι' αυτό η σημαία δεν μπαίνει σε όλο το πρόγραμμα.
 */
#include "tsne.h"
#include <math.h>

/* Μόνο για τον clang (το OpenCilk): «διανυσματοποίησε 4 τη φορά, χωρίς ξεδίπλωμα».
 * Χωρίς αυτό ο clang παίρνει 16 στοιχεία ανά επανάληψη (4 x 4), και επειδή οι γραμμές
 * έχουν συνήθως 14-17 γείτονες, τα περισσότερα πάνε στο βαθμωτό υπόλοιπο, με μία exp
 * τη φορά: β στο k49_norm_10NN 49 ms έναντι 30 του gcc. Με αυτό: 31 ms. Ο gcc δεν
 * χρειάζεται τίποτα (για αυτόν το VEC_SHORT είναι κενό). */
#ifdef __clang__
#define VEC_SHORT _Pragma("clang loop vectorize_width(4) interleave_count(1)")
#else
#define VEC_SHORT
#endif

#define H_TOL     1e-5   /* σταμάτα όταν |H - στόχος| < H_TOL (από την εκφώνηση) */
#define MAX_STEPS 100    /* ... ή μετά από τόσα βήματα                          */

/* Η εντροπία της γραμμής για ένα δοσμένο β.
 *
 * Ο ορισμός είναι H = -Σ p_k log p_k, με p_k ανάλογο του w_k^β. Για να μην
 * υπολογίζουμε δυνάμεις και να μην έχουμε υπερχείλιση, δουλεύουμε με
 * lr[k] = log(w_k / w_max) <= 0 (υπολογισμένο μία φορά). Τότε
 *
 *   e_k = (w_k / w_max)^β = exp(β lr[k])     πάντα μέσα στο (0, 1]
 *   p_k = e_k / S,   S = Σ e_k
 *   log p_k = β lr[k] - log S
 *
 * και αντικαθιστώντας στον ορισμό:
 *
 *   H = -Σ p_k (β lr[k] - log S) = log S - β (Σ e_k lr[k]) / S = log S - β T / S
 *
 * Δηλαδή ένα πέρασμα με δύο αθροίσματα (S και T) και ένα μόνο log στο τέλος,
 * αντί για ένα log ανά στοιχείο. */
static double entropy(const double *lr, int64_t d, double beta) {
  double S = 0.0, T = 0.0;
  VEC_SHORT
  for (int64_t k = 0; k < d; k++) {
    double e = exp(beta * lr[k]);
    S += e;
    T += e * lr[k];
  }
  return log(S) - beta * T / S;
}

double bisect_row(const double *w, int64_t d, double wmax, double target, double *c) {
  /* Χρησιμοποιούμε το c (εκεί που θα γραφτεί το αποτέλεσμα) ως πρόχειρο για τα
   * lr[k], ώστε να μη δεσμεύουμε μνήμη για κάθε γραμμή. */
  VEC_SHORT
  for (int64_t k = 0; k < d; k++) c[k] = log(w[k] / wmax);

  /* Όσο μεγαλώνει το β, η κατανομή «μυτερώνει» και η εντροπία πέφτει. Στο β = 0
   * η εντροπία είναι log d, πάνω από τον στόχο. Άρα υπάρχει ένα σημείο όπου τον
   * περνά, και το ψάχνουμε σε δύο στάδια:
   *   1. δεν ξέρουμε ακόμα άνω όριο (bracketed = 0): διπλασιάζουμε το β μέχρι η
   *      εντροπία να πέσει κάτω από τον στόχο·
   *   2. έχουμε πλέον διάστημα [lo, hi] με τη λύση μέσα: το κόβουμε στη μέση. */
  double lo = 0.0, hi = 0.0, beta = 1.0;
  int bracketed = 0;
  for (int step = 0; step < MAX_STEPS; step++) {
    double H = entropy(c, d, beta);
    if (fabs(H - target) < H_TOL) break;
    if (H > target) {                        /* πολύ επίπεδη: το β να μεγαλώσει */
      lo = beta;
      beta = bracketed ? 0.5 * (lo + hi) : 2.0 * beta;
    } else {                                 /* πολύ μυτερή: το β να μικρύνει   */
      hi = beta;
      bracketed = 1;
      beta = 0.5 * (lo + hi);
    }
  }

  /* Με το τελικό β, οι πιθανότητες: e_k = exp(β lr[k]), διαιρεμένα με το
   * άθροισμά τους. Εδώ το c παύει να είναι πρόχειρο. */
  double S = 0.0;
  VEC_SHORT
  for (int64_t k = 0; k < d; k++) {
    c[k] = exp(beta * c[k]);
    S += c[k];
  }
  for (int64_t k = 0; k < d; k++) c[k] /= S;
  return beta;
}
