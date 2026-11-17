/* attraction_row.c -- phase 2 (attraction), the work for one row. See tsne.h. */
#include "tsne.h"

/* F_i = sum over the neighbors j of i:  p_ij (1 + |y_i - y_j|^2)^-1 (y_i - y_j)
 *
 * P[k] and W->row[k] are read in order; Y[2*j], Y[2*j+1] is a jump in memory
 * for every neighbor. Only F[2*i], F[2*i+1] are written. */
void attraction_row(const graph_t *W, const double *P, const double *Y, int64_t i, double *F) {
  double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0.0, fy = 0.0;
  for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
    int64_t j = W->row[k];
    double dx = xi - Y[2 * j];
    double dy = yi - Y[2 * j + 1];
    double a = P[k] / (1.0 + dx * dx + dy * dy);   /* the entry a_ij of A */
    fx += a * dx;
    fy += a * dy;
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}
