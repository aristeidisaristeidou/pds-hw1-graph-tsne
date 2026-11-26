/* walk.c (OpenMP) -- φάση 5: το walk του Barnes-Hut. Βλ. src/common/tsne.h και
 * src/common/bh.h.
 *
 * Τα σημεία είναι ανεξάρτητα: το δέντρο μόνο διαβάζεται, και κάθε σημείο γράφει
 * τη δική του θέση του Frep. Επειδή είναι σε σειρά Morton, ένα κομμάτι διαδοχικών
 * σημείων είναι ένα κομμάτι του επιπέδου, και το thread που το παίρνει βρίσκει τα
 * ίδια κελιά στην cache του από το ένα σημείο στο άλλο. Γι' αυτό δίνουμε κομμάτια
 * και όχι σκόρπια σημεία. Σημεία σε πυκνές περιοχές περπατούν περισσότερα κελιά,
 * οπότε μοιράζονται δυναμικά (split.h).
 *
 * Το Z είναι το μόνο που γράφουν όλοι. reduction(+:zsum): κάθε thread αθροίζει σε
 * δικό του zsum και στο τέλος προστίθενται όλα. Η σειρά των προσθέσεων αλλάζει από
 * εκτέλεση σε εκτέλεση, γι' αυτό το Z διαφέρει στο τελευταίο ψηφίο (~1e-14). */
#include "bh.h"
#include "split.h"

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);

  points_schedule(B->n);
  double zsum = 0.0;
  #pragma omp parallel for schedule(runtime) reduction(+:zsum)
  for (int64_t i = 0; i < B->n; i++) {
    bh_sum_t s = bh_point(B, open2, i);
    int64_t orig = B->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  /* Δεύτερο πέρασμα: το Z είναι γνωστό μόνο τώρα. Ίσο κόστος, άρα static. */
  #pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < 2 * B->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}
