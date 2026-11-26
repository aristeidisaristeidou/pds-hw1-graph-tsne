/* sum.h (OpenCilk) -- ένα άθροισμα που μπορούν να αυξάνουν πολλοί workers μαζί.
 *
 * Ένα κοινό `double z` που το αυξάνουν όλοι θα ήταν race condition. Ο reducer του Cilk
 * δίνει σε κάθε worker που κλέβει δουλειά ένα δικό του αντίγραφο (που ξεκινά από το
 * zero), και όταν τα κομμάτια ξαναενώνονται, ενώνει και τα αντίγραφα με το add. Το
 * αντίστοιχο του reduction(+:z) του OpenMP.
 *
 * Κάθε πρόσβαση σε reducer κοστίζει μια αναζήτηση του σωστού αντιγράφου. Γι' αυτό μέσα
 * σε ένα κομμάτι αθροίζουμε σε απλή τοπική μεταβλητή, και στον reducer μία φορά ανά
 * κομμάτι. Η σειρά των προσθέσεων αλλάζει από εκτέλεση σε εκτέλεση: το αποτέλεσμα
 * διαφέρει στο τελευταίο ψηφίο. */
#ifndef SUM_H
#define SUM_H
#include <cilk/cilk.h>

static void sum_zero(void *v) { *(double *)v = 0.0; }
static void sum_add(void *left, void *right) { *(double *)left += *(double *)right; }

#endif
