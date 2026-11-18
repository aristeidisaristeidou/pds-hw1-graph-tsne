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

/* ---- Phases 3-5: the repulsion, with a quadtree and Barnes-Hut ---------
 *
 * Two trees, to compare. Both sort the points in Morton order into Ys (point
 * p of Ys is the original point perm[p]), so the points of a cell are
 * consecutive: start .. start+count-1. Three phases each:
 *   build   : sort the points, lay out the cells            (phase 3)
 *   centers : the number of points and center of mass of every cell (phase 4)
 *   walk    : for every point, Frep (2n, original order, divided by Z) and Z
 *                                                            (phase 5)
 * A tree starts as all zeros ({0}); the first build allocates, later builds
 * reuse the memory (as the iterations of t-SNE would).
 * The walk of one point is in src/common/bh.h.                             */

/* Fixed depth: a full tree down to a 2^L x 2^L grid of leaves. Level l is a
 * dense array of 4^l cells in Morton order, and the levels follow each other
 * in one array: level l starts at (4^l - 1)/3, and the four children of
 * cell g are 4g+1 .. 4g+4.                                                 */
typedef struct { double cx, cy; int32_t start, count; } cell_t;
typedef struct {
  int64_t n, ncell;
  int L;
  double x0, y0, side;
  cell_t *cell;
  double *Ys;          /* 2n */
  int32_t *perm;       /* n  */
  uint32_t *leaf_of;   /* n, work: the leaf of every point */
} ftree_t;

void ftree_build(ftree_t *T, const double *Y, int64_t n, int L);
void ftree_centers(ftree_t *T);
/* m: a cell with at most m points is summed directly, not opened (0: never) */
void ftree_walk(const ftree_t *T, double theta, int m, double *Frep, double *Z);
void ftree_free(ftree_t *T);

/* Adaptive: a cell is split only while it holds more than m points and is
 * above level D (points at the same place can never be separated). Only the
 * cells that exist are stored; the four children of a node are side by side,
 * after their parent, so node 0 is the root.                               */
typedef struct {
  double cx, cy;
  int32_t start, count;
  int32_t child;       /* its first child; -1 for a leaf */
  int32_t level;
} node_t;
typedef struct {
  int64_t n, nnode, capacity;
  int m, D;
  double x0, y0, side;
  node_t *node;
  double *Ys;          /* 2n */
  int32_t *perm;       /* n: points at ibuf[0] or ibuf[1] */
  uint64_t *kbuf[2];   /* n each, work: Morton keys (radix sort) */
  int32_t *ibuf[2];    /* n each, work: the points, being sorted */
  const uint64_t *key; /* n: the sorted keys */
} atree_t;

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D);
void atree_centers(atree_t *T);
void atree_walk(const atree_t *T, double theta, double *Frep, double *Z);
void atree_free(atree_t *T);

/* ---- The exact repulsion, O(n^2) (src/<version>/direct.c) --------------
 * Frep (2n, divided by Z) and Z, every pair of points one by one.          */
void compute_repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z);

/* ---- Step 4: the gradient (src/<version>/gradient.c) -------------------
 * grad : 2n,  4 (Fattr - Frep)                                             */
void compute_gradient(int64_t n, const double *Fattr, const double *Frep, double *grad);

/* ---- Output (src/common/output.c) --------------------------------------
 * Writes <dir>/<graph>.beta.bin (n doubles), .Fattr.bin and .Frep.bin (2n
 * doubles each, point i at [2i], [2i+1]) and <graph>.Z.txt. Raw doubles as
 * they are in memory. Returns 0 if all went well.                          */
int save_outputs(const char *dir, const char *base, int64_t n, const double *beta,
                 const double *Fattr, const double *Frep, double Z);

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
