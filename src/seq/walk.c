/* walk.c (σειριακό) -- φάση 5: το walk του Barnes-Hut, για οποιοδήποτε από τα
 * δύο δέντρα. Βλ. src/common/tsne.h και src/common/bh.h. */
#include "bh.h"

void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z) {
  double open2[64];
  open_distances(B->side, theta, B->levels, open2);   /* το κριτήριο ανά επίπεδο */

  /* Κάθε σημείο μόνο του. Η σειρά είναι η Morton (i = θέση στους xs, ys), όχι η
   * αρχική: διαδοχικά σημεία είναι κοντά στο επίπεδο, άρα περπατούν σχεδόν τα
   * ίδια κελιά και τα βρίσκουν ήδη στην cache. 1,7-2,2 φορές ταχύτερα από την
   * αρχική σειρά. Το αποτέλεσμα γράφεται στην ΑΡΧΙΚΗ θέση, μέσω του perm. */
  double zsum = 0.0;
  for (int64_t i = 0; i < B->n; i++) {
    bh_sum_t s = bh_point(B, open2, i);
    int64_t orig = B->perm[i];
    Frep[2 * orig] = s.fx;
    Frep[2 * orig + 1] = s.fy;
    zsum += s.z;
  }
  /* Το Z είναι άθροισμα πάνω σε ΟΛΑ τα σημεία, άρα είναι γνωστό μόνο τώρα. Γι'
   * αυτό η διαίρεση γίνεται σε δεύτερο πέρασμα. */
  for (int64_t k = 0; k < 2 * B->n; k++) Frep[k] /= zsum;
  *Z = zsum;
}
