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
 *   cond : nnz, cond[k] = p_{j|i}, only in rows that are not uniform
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
 * Two trees, to compare; both are stored the same way, so one walk serves
 * both (src/<version>/walk.c, the work for one point in src/common/bh.h).
 *
 * Both sort the points in Morton order into xs, ys (point p is the original
 * point perm[p]), so the points of any cell are consecutive:
 * start .. start+count-1.
 *
 * The tree is an array of QUADS: a quad holds the four children of one cell,
 * side by side, so that the walk tests all four with one AVX2 instruction.
 * Quad 0 holds the children of the root. A child is either opened (next = the
 * quad of its own children) or summed point by point (next = -1).
 *
 * Phases:  build   = sort the points, lay out the quads          (phase 3)
 *          centers = count, center of mass and next of every child (phase 4)
 *          walk    = Frep (2n, original order, divided by Z) and Z (phase 5)
 * A tree starts as all zeros ({0}); the first build allocates, later builds
 * reuse the memory (as the iterations of t-SNE would).                     */

typedef struct {
  double cx[4], cy[4];   /* centers of mass of the four children            */
  int32_t count[4];      /* their number of points (0: an empty child)      */
  int32_t start[4];      /* their first point                               */
  int32_t next[4];       /* the quad of a child's children; -1: sum directly */
  int32_t level;         /* the level of the four children (root: 0)        */
  int32_t pad[3];        /* 128 bytes: two cache lines                      */
} bhquad_t;

/* What the walk needs, whatever the tree. */
typedef struct {
  int64_t n;
  int levels;            /* the deepest level a quad can have               */
  int root_leaf;         /* the root is not split: sum all points directly  */
  double x0, y0, side;   /* the bounding square                             */
  bhquad_t *quad;
  int64_t nquad;
  double *xs, *ys;       /* n + 4: the points in Morton order, then 4 zeros */
  int32_t *perm;         /* n                                               */
} bhtree_t;

/* Phase 5 (src/<version>/walk.c). */
void bh_walk(const bhtree_t *B, double theta, double *Frep, double *Z);

/* Fixed depth: a full tree down to a 2^L x 2^L grid of leaves (L >= 1).
 * Cell g of the full tree (level l starts at (4^l - 1)/3, the children of g
 * are 4g+1 .. 4g+4) has its children in quad g; so the quads are every cell
 * above the leaves, level by level, each level in Morton order. A child with
 * at most m points is summed directly instead of being opened.            */
typedef struct {
  bhtree_t bh;
  int L, m;
  uint32_t *leaf_of;     /* n, work: the leaf of every point */
} ftree_t;

void ftree_build(ftree_t *T, const double *Y, int64_t n, int L, int m);
void ftree_centers(ftree_t *T);
void ftree_free(ftree_t *T);

/* Adaptive: a cell is split only while it holds more than m points and is
 * above level D (points at the same place can never be separated). Only the
 * cells that exist are stored. Quads are created level by level, so the
 * children of a quad always come after it.                                 */
typedef struct {
  bhtree_t bh;
  int m, D;
  int64_t capacity;      /* quads allocated */
  uint64_t *kbuf[2];     /* n each, work: Morton keys (radix sort) */
  int32_t *ibuf[2];      /* n each, work: the points, being sorted */
  const uint64_t *key;   /* n: the sorted keys */
  /* Work arrays of the parallel versions (the sequential one leaves them 0): */
  int64_t *hist;         /* threads x 2048: one radix histogram per thread */
  int hist_threads;
  int32_t *split;        /* per quad of one level: where its new quads go */
  int64_t split_cap;
  int nlev;              /* the quads of level l+1 are lev[l] .. lev[l+1]-1 */
  int64_t lev[33];
} atree_t;

void atree_build(atree_t *T, const double *Y, int64_t n, int m, int D);
void atree_centers(atree_t *T);
void atree_free(atree_t *T);

/* ---- The exact repulsion, O(n^2) (src/<version>/direct.c) --------------
 * Frep (2n, divided by Z) and Z, every pair of points once.                */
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
