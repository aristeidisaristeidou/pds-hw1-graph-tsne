/* tsne.h -- what all four versions (seq, pthreads, openmp, cilk) share.
 *
 * The work for ONE row is written once, as inline functions in kernels.h.
 * A version writes only the loops: how the rows are shared among threads.
 */
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>

/* The graph, by rows. W is symmetric, so the columns of the file are also
 * its rows. The neighbors of node i are idx[k], with weights val[k], for
 * k in ptr[i] .. ptr[i+1]-1, sorted by idx. Indices are 32-bit: half the
 * memory to move in the loops over the nonzeros.
 *
 * Every array "of size nnz" (cond, P) is in the same order as val: entry k
 * of row i, with j = idx[k], holds the value for the pair (i, j).
 * Dense 2 x n arrays (Y, Fattr) hold point i at [2*i], [2*i+1].            */
typedef struct {
  int64_t n, nnz;
  int64_t *ptr;   /* n + 1 */
  int32_t *idx;   /* nnz   */
  double  *val;   /* nnz   */
} csr_t;

/* ---- Phase 1: P from W (src/<version>/pmatrix.c) ----------------------- */

/* Step 1, every row on its own:
 *   beta : n,   the local scale (0 where the row is uniform)
 *   cond : nnz, cond[k] = p_{j|i}
 *   unif : n,   1/d_i where row i is uniform, 0 elsewhere                  */
void compute_conditional(const csr_t *G, double u, double *beta, double *cond, double *unif);

/* Step 2: P[k] = (p_{j|i} + p_{i|j}) / (2n); P sums to 1. */
void symmetrize(const csr_t *G, const double *cond, const double *unif, double *P);

/* The bisection for one non-uniform row (src/common/bisect.c, compiled with
 * -ffast-math so that the compiler uses a vector exp). w: the d weights of
 * the row, wmax: their maximum, target: the entropy wanted. Writes the d
 * probabilities p_{j|i} to c and returns beta.                             */
double bisect_row(const double *w, int64_t d, double wmax, double target, double *c);

/* ---- Phase 2: the attraction (src/<version>/attraction.c) -------------- */

/* Fattr : 2n,  F_i = sum_j p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j) */
void compute_attraction(const csr_t *G, const double *P, const double *Y, double *Fattr);

/* ---- Checks and time (src/common/check.c) ------------------------------ */

/* What the code assumes about W: indices in range and sorted inside every
 * row, no diagonal, positive weights, symmetric. Prints the problem and
 * exits. Not part of the timed computation.                                */
void check_graph(const csr_t *G);

/* max_k |a[k] - b[k]| */
double max_abs_diff(const double *a, const double *b, int64_t len);

/* max_k |x[k] - ref[k]| / max_k |ref[k]|: the error measure of the statement */
double rel_max_err(const double *x, const double *ref, int64_t len);

/* The sum of P (should be 1) and max |p_ij - p_ji| (should be 0). */
void check_P(const csr_t *G, const double *P, double *sum, double *asym);

/* Wall-clock time in seconds. */
double now(void);

#endif
