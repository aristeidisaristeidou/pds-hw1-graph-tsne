/* tsne.h -- what all four versions (seq, pthreads, openmp, cilk) share.
 *
 * The graph W is in CSC form (see starter/data.h). W is symmetric, so we read
 * column i as row i: the neighbors of node i are W->row[k], with weights
 * W->val[k], for k in W->colptr[i] .. W->colptr[i+1]-1.
 *
 * Every array "of size nnz" below (cond, P) is in the same order as W->val:
 * entry k of row i, with j = W->row[k], holds the value for the pair (i, j).
 */
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>
#include "data.h"

/* ---- Phase 1: P from W ------------------------------------------------- */

/* Written once per version, in src/<version>/pmatrix.c.
 *   beta : n,   the local scale of every node (0 where the row is uniform)
 *   P    : nnz, the symmetric p_ij, with the pattern of W; sums to 1        */
void compute_P(const graph_t *W, double u, double *beta, double *P);

/* The work for ONE row, the same in every version (src/common/prow.c).
 * A version only decides how the rows are shared among threads.            */

/* Row i: find beta_i and write p_{j|i} for its entries into cond.
 * Reads and writes only the entries of row i. Returns beta_i.              */
double prow_conditional(const graph_t *W, int64_t i, double u, double *cond);

/* Row i: P[k] = (p_{j|i} + p_{i|j}) / (2n). Reads cond of other rows, writes
 * only the entries of row i. Returns how many (j, i) were not found (0 for a
 * symmetric pattern).                                                      */
int64_t prow_symmetrize(const graph_t *W, int64_t i, const double *cond, double *P);

/* Position of the entry (j, i) inside row j, by binary search; -1 if absent.
 * Needs the indices of every row sorted (check_graph verifies it).         */
int64_t find_entry(const graph_t *W, int64_t j, int64_t i);

/* ---- Phase 2: the attraction (a sparse x dense product) ---------------- */

/* Dense 2 x n arrays (Y, Fattr) hold point i at [2*i], [2*i+1].            */

/* Written once per version, in src/<version>/attraction.c.
 *   Fattr : 2n,  F_i = sum_j p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j)       */
void compute_attraction(const graph_t *W, const double *P, const double *Y, double *Fattr);

/* The work for ONE row (src/common/attraction_row.c): writes only F of i.  */
void attraction_row(const graph_t *W, const double *P, const double *Y, int64_t i, double *F);

/* ---- Checks (src/common/check.c) --------------------------------------- */

/* What the code assumes about W: indices in range and sorted inside every
 * row, no diagonal, positive weights. Prints the problem and exits.        */
void check_graph(const graph_t *W);

/* max_k |a[k] - b[k]| */
double max_abs_diff(const double *a, const double *b, int64_t len);

/* max_k |x[k] - ref[k]| / max_k |ref[k]|: the error measure of the statement */
double rel_max_err(const double *x, const double *ref, int64_t len);

/* The sum of P (should be 1) and max |p_ij - p_ji| (should be 0). */
void check_P(const graph_t *W, const double *P, double *sum, double *asym);

#endif
