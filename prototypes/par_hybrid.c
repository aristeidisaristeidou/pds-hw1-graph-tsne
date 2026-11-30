/* par_hybrid.c -- prototype, NOT part of the repository. Built against 1d20b1e.
 *
 * A hybrid quadtree, in parallel (OpenMP): a dense grid for the top L0 levels,
 * built at once, and adaptive refinement below it, only for the cells of
 * level L0 with more than m points (down to level D). Same storage (quads) as
 * the repository, so the walk is the same; it visits the same cells as the
 * adaptive tree with the same m and D.
 *
 *   H-full : radix sort of the full keys (as A-omp), then the top grid at once
 *            (binary search per cell of level L0), then refinement level by level
 *   H-top  : radix sort of the top 2*L0 bits of the keys only; then only the
 *            points of the crowded cells are sorted further (inside each cell);
 *            then refinement level by level
 *
 * Compared with F-radix, F-atom and A-omp of par_trees.c (included below), at
 * 1..16 threads, and in the whole repulsion (build + centers + walk).
 *
 * From graph-t-sne/:
 *   gcc -std=gnu11 -O3 -march=native -fopenmp -Isrc/common -Istarter -I../prototypes \
 *       -o ../prototypes/par_hybrid ../prototypes/par_hybrid.c src/seq/tree_fixed.c \
 *       src/seq/tree_adaptive.c src/seq/walk.c src/common/check.c starter/data.c -lmatio -lm
 *   ../prototypes/par_hybrid data/com-Amazon [reps] [copies] [blob]
 * blob = 1: 10% of the points moved into a blob 0.001 x side wide (crowded).
 */
#define main par_trees_main
#include "par_trees.c"
#undef main

typedef struct { int L0; int64_t top; } hinfo_t;   /* top: number of dense quads */

/* Stable parallel radix sort of the bits lo_bit .. hi_bit-1 of the keys. */
static int par_radix_sort_bits(uint64_t *kbuf[2], int32_t *ibuf[2], int64_t n, int lo_bit, int hi_bit) {
  int src = 0;
  for (int shift = lo_bit; shift < hi_bit; shift += RADIX_BITS) {
    int bits = hi_bit - shift < RADIX_BITS ? hi_bit - shift : RADIX_BITS;
    uint64_t mask = ((uint64_t)1 << bits) - 1;
    const uint64_t *k = kbuf[src];
    const int32_t *id = ibuf[src];
    uint64_t *k2 = kbuf[1 - src];
    int32_t *id2 = ibuf[1 - src];
    #pragma omp parallel
    {
      int t = omp_get_thread_num(), p = omp_get_num_threads();
      int64_t lo = n * t / p, hi = n * (t + 1) / p;
      int64_t *h = RH[t];
      memset(h, 0, sizeof RH[0]);
      for (int64_t i = lo; i < hi; i++) h[(k[i] >> shift) & mask]++;
      #pragma omp barrier
      #pragma omp single
      {
        int64_t sum = 0;
        for (uint64_t b = 0; b <= mask; b++)
          for (int u = 0; u < p; u++) { int64_t c = RH[u][b]; RH[u][b] = sum; sum += c; }
      }
      for (int64_t i = lo; i < hi; i++) {
        int64_t q = h[(k[i] >> shift) & mask]++;
        k2[q] = k[i]; id2[q] = id[i];
      }
    }
    src = 1 - src;
  }
  return src;
}

/* Sort a short range by its low `bits` bits (stable): insertion sort when
 * short, radix sort otherwise (tk, ti: scratch of the same length). */
static void local_sort(uint64_t *k, int32_t *id, uint64_t *tk, int32_t *ti, int64_t len, int bits) {
  if (len <= 64) {
    for (int64_t a = 1; a < len; a++) {
      uint64_t kk = k[a]; int32_t ii = id[a]; int64_t b = a - 1;
      while (b >= 0 && k[b] > kk) { k[b + 1] = k[b]; id[b + 1] = id[b]; b--; }
      k[b + 1] = kk; id[b + 1] = ii;
    }
    return;
  }
  uint64_t *ks = k, *kd = tk; int32_t *is = id, *idd = ti;
  int passes = 0;
  for (int shift = 0; shift < bits; shift += RADIX_BITS) {
    int64_t cnt[RADIX];
    memset(cnt, 0, sizeof cnt);
    for (int64_t a = 0; a < len; a++) cnt[(ks[a] >> shift) & (RADIX - 1)]++;
    int64_t s = 0;
    for (int b = 0; b < RADIX; b++) { int64_t c = cnt[b]; cnt[b] = s; s += c; }
    for (int64_t a = 0; a < len; a++) {
      int64_t q = cnt[(ks[a] >> shift) & (RADIX - 1)]++;
      kd[q] = ks[a]; idd[q] = is[a];
    }
    uint64_t *tk2 = ks; ks = kd; kd = tk2;
    int32_t *ti2 = is; is = idd; idd = ti2;
    passes++;
  }
  if (passes % 2) { memcpy(k, ks, (size_t)len * sizeof *k); memcpy(id, is, (size_t)len * sizeof *id); }
}

static void ensure_capacity(atree_t *T, int64_t need, int64_t used) {
  if (need <= T->capacity) return;
  while (T->capacity < need) T->capacity *= 2;
  bhquad_t *q = xalloc((size_t)T->capacity * sizeof *q);
  memcpy(q, T->bh.quad, (size_t)used * sizeof *q);
  free(T->bh.quad);
  T->bh.quad = q;
}

/* Refinement, level by level, from the quads lo .. hi-1 (whose next[] are
 * not set yet). Records the levels in LEV/NLEV for the centers. */
static void refine(atree_t *T, int64_t lo, int64_t hi) {
  bhtree_t *B = &T->bh;
  int m = T->m, D = T->D;
  NLEV = 0;
  LEV[NLEV++] = lo;
  while (lo < hi) {
    int64_t len = hi - lo;
    if (len > SPLcap) { free(SPL); SPLcap = 2 * len; SPL = xalloc((size_t)SPLcap * sizeof *SPL); }
    #pragma omp parallel for schedule(static) if (len >= 256)
    for (int64_t k = lo; k < hi; k++) {
      const bhquad_t *Q = &B->quad[k];
      int s = 0;
      for (int c = 0; c < 4; c++) s += (Q->count[c] > m && Q->level < D);
      SPL[k - lo] = s;
    }
    int64_t total = 0;
    for (int64_t k = 0; k < len; k++) { int32_t v = SPL[k]; SPL[k] = (int32_t)total; total += v; }
    ensure_capacity(T, hi + total, hi);
    #pragma omp parallel for schedule(static) if (len >= 256)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      int64_t j = hi + SPL[k - lo];
      for (int c = 0; c < 4; c++) {
        if (Q->count[c] > m && Q->level < D) {
          Q->next[c] = (int32_t)j;
          fill_quad(T, j, Q->start[c], Q->count[c], Q->level + 1);
          j++;
        } else Q->next[c] = -1;
      }
    }
    lo = hi; hi += total;
    LEV[NLEV++] = lo;
  }
  B->nquad = hi;
  NLEV--;
}

static void hybrid_build(atree_t *T, hinfo_t *h, const double *Y, int64_t n, int m, int D, int L0, int full) {
  bhtree_t *B = &T->bh;
  B->n = n; B->levels = D; B->root_leaf = (n <= m);
  T->m = m; T->D = D;
  h->L0 = L0; h->top = level_start(L0);
  par_bounding_square(Y, n, &B->x0, &B->y0, &B->side);
  int64_t gmax = ((int64_t)1 << D) - 1;
  double scale = (double)(gmax + 1) / B->side;
  #pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; i++) {
    T->kbuf[0][i] = morton_key(Y[2 * i], Y[2 * i + 1], B->x0, B->y0, scale, gmax);
    T->ibuf[0][i] = (int32_t)i;
  }
  int sh = 2 * (D - L0);
  int w = full ? par_radix_sort(T->kbuf, T->ibuf, n, 2 * D) : par_radix_sort_bits(T->kbuf, T->ibuf, n, sh, 2 * D);
  uint64_t *key = T->kbuf[w];
  int32_t *id = T->ibuf[w];
  T->key = key;
  ensure_capacity(T, h->top + 4, 0);

  /* The cells of level L0, all at once: cell c (Morton number) is child c%4
   * of quad level_start(L0-1) + c/4. */
  bhquad_t *last = B->quad + level_start(L0 - 1);
  int64_t ncell = (int64_t)1 << (2 * L0);
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < ncell; c++) {
    int64_t lo = 0, hi = n;
    while (lo < hi) { int64_t mid = (lo + hi) / 2; if ((key[mid] >> sh) < (uint64_t)c) lo = mid + 1; else hi = mid; }
    last[c / 4].start[c % 4] = (int32_t)lo;
  }
  #pragma omp parallel for schedule(static)
  for (int64_t c = 0; c < ncell; c++) {
    int64_t e = c + 1 < ncell ? last[(c + 1) / 4].start[(c + 1) % 4] : n;
    last[c / 4].count[c % 4] = (int32_t)(e - last[c / 4].start[c % 4]);
  }
  /* H-top: only the crowded cells need their points in full Morton order. */
  if (!full && L0 < D) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t c = 0; c < ncell; c++) {
      int64_t st = last[c / 4].start[c % 4], cnt = last[c / 4].count[c % 4];
      if (cnt > m) local_sort(key + st, id + st, T->kbuf[1 - w] + st, T->ibuf[1 - w] + st, cnt, sh);
    }
  }
  B->perm = id;
  #pragma omp parallel for schedule(static)
  for (int64_t q = 0; q < n; q++) {
    int64_t i = id[q];
    B->xs[q] = Y[2 * i]; B->ys[q] = Y[2 * i + 1];
  }
  for (int k = 0; k < 4; k++) B->xs[n + k] = B->ys[n + k] = 0.0;

  B->nquad = h->top; NLEV = 0;
  if (B->root_leaf) return;
  /* The quads of level L0-1 are the first "frontier": their children are the
   * cells of level L0; the crowded ones get refinement quads after h->top. */
  for (int64_t g = level_start(L0 - 1); g < h->top; g++) B->quad[g].level = L0;
  /* refine() works on quads lo..hi-1 and appends after hi: run it on the last
   * dense level, then shift nothing (new quads go after h->top = hi). */
  refine(T, level_start(L0 - 1), h->top);
  /* refine() recorded the dense level as its first level; drop it (its
   * centers are done with the dense levels). */
  for (int d = 0; d < NLEV; d++) LEV[d] = LEV[d + 1];
  NLEV--;
}

static void hybrid_centers(atree_t *T, const hinfo_t *h) {
  bhtree_t *B = &T->bh;
  if (B->root_leaf) return;
  int m = T->m, L0 = h->L0;
  for (int d = NLEV - 1; d >= 0; d--) {                    /* refinement, deepest first */
    int64_t lo = LEV[d], hi = LEV[d + 1];
    #pragma omp parallel for schedule(static) if (hi - lo >= 256)
    for (int64_t k = lo; k < hi; k++) {
      bhquad_t *Q = &B->quad[k];
      for (int c = 0; c < 4; c++) {
        if (Q->next[c] < 0) center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
        else { int32_t cnt; merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]); }
      }
    }
  }
  int64_t first = level_start(L0 - 1), count = (int64_t)1 << (2 * (L0 - 1));
  #pragma omp parallel for schedule(static) if (count >= 256)
  for (int64_t g = first; g < first + count; g++) {     /* the cells of level L0 */
    bhquad_t *Q = &B->quad[g];
    for (int c = 0; c < 4; c++) {
      if (Q->next[c] < 0) center_of_points(B->xs, B->ys, Q->start[c], Q->count[c], &Q->cx[c], &Q->cy[c]);
      else { int32_t cnt; merge_children(&B->quad[Q->next[c]], &cnt, &Q->cx[c], &Q->cy[c]); }
    }
  }
  for (int l = L0 - 2; l >= 0; l--) {                    /* dense levels, as the fixed tree */
    first = level_start(l); count = (int64_t)1 << (2 * l);
    #pragma omp parallel for schedule(static) if (count >= 256)
    for (int64_t g = first; g < first + count; g++) {
      bhquad_t *Q = &B->quad[g];
      Q->level = l + 1;
      for (int c = 0; c < 4; c++) {
        int64_t hh = 4 * g + 1 + c;
        const bhquad_t *K = &B->quad[hh];
        merge_children(K, &Q->count[c], &Q->cx[c], &Q->cy[c]);
        Q->start[c] = K->start[0];
        Q->next[c] = Q->count[c] > m ? (int32_t)hh : -1;
      }
    }
  }
}

/* ---- The experiment ----------------------------------------------------- */

#define NH 7
static const char *HNAME[NH] = {"F-radix", "F-atom", "A-omp", "H-full L", "H-top L", "H-full L-2", "H-top L-2"};

int main(int argc, char **argv) {
  state_t S;
  if (argc < 2 || read_state(argv[1], &S)) { fprintf(stderr, "usage: %s data/<graph> [reps] [copies] [blob]\n", argv[0]); return 1; }
  int reps = argc > 2 ? atoi(argv[2]) : 9, copies = argc > 3 ? atoi(argv[3]) : 1, blob = argc > 4 ? atoi(argv[4]) : 0;
  int64_t n = S.n * copies;
  double *Y = xalloc(2 * (size_t)n * sizeof *Y);
  for (int j = 0; j < copies; j++)
    for (int64_t i = 0; i < S.n; i++) {
      int64_t k = j * S.n + i;
      Y[2 * k] = S.Y0[2 * i] + 0.05 * j * sin(1.7 * (double)i);
      Y[2 * k + 1] = S.Y0[2 * i + 1] + 0.05 * j * cos(2.3 * (double)i);
    }
  if (blob) {                                   /* 10% of the points into a blob */
    double x0, y0, side; bounding_square(Y, n, &x0, &y0, &side);
    uint64_t r = 12345;
    for (int64_t i = 0; i < n; i += 10) {
      double u[2];
      for (int a = 0; a < 2; a++) { r = r * 6364136223846793005ull + 1442695040888963407ull; u[a] = ((r >> 11) + 0.5) / 9007199254740992.0; }
      double g = sqrt(-2.0 * log(u[0]));
      Y[2 * i] = x0 + 0.5 * side + 0.001 * side * g * cos(6.283185307179586 * u[1]);
      Y[2 * i + 1] = y0 + 0.5 * side + 0.001 * side * g * sin(6.283185307179586 * u[1]);
    }
  }
  int L = 1; while (L < 12 && ((int64_t)4 << (2 * L)) < n) L++;
  int m = 16, D = 16, PMAX = 16;
  int L0[4] = {L, L, L - 2, L - 2}, FULL[4] = {1, 0, 1, 0};
  printf("== %s x %d%s: n = %lld; fixed L = %d, m = %d; adaptive and hybrid D = %d; hybrid L0 = %d or %d\n",
         argv[1], copies, blob ? " + blob" : "", (long long)n, L, m, D, L, L - 2);

  int64_t nleaf = (int64_t)1 << (2 * L);
  FLUSH = xalloc(64u << 20);
  for (int b = 0; b < 2; b++) { FK[b] = xalloc((size_t)n * sizeof *FK[b]); FI[b] = xalloc((size_t)n * sizeof *FI[b]); }
  FC = xalloc((size_t)nleaf * sizeof *FC); FCUR = xalloc((size_t)nleaf * sizeof *FCUR);

  ftree_t F[2] = {{{0}}}; atree_t A = {{0}}, H[4] = {{{0}}}, Aseq = {{0}};
  hinfo_t HI[4];
  for (int v = 0; v < 2; v++) { ftree_build(&F[v], Y, n, L, m); ftree_centers(&F[v]); }
  atree_build(&A, Y, n, m, D); atree_centers(&A);
  atree_build(&Aseq, Y, n, m, D); atree_centers(&Aseq);
  for (int v = 0; v < 4; v++) { atree_build(&H[v], Y, n, m, D); atree_centers(&H[v]); }

  double *Fs = xalloc(2 * (size_t)n * 8), *Fw = xalloc(2 * (size_t)n * 8), Zs, Zw;
  bh_walk(&Aseq.bh, S.theta, Fs, &Zs);                /* the adaptive tree, sequential */
  omp_set_num_threads(PMAX);
  printf("same forces as the sequential adaptive tree (16 threads), rel. difference in F:");
  for (int v = 0; v < 4; v++) {
    hybrid_build(&H[v], &HI[v], Y, n, m, D, L0[v], FULL[v]); hybrid_centers(&H[v], &HI[v]);
    walk_omp(&H[v].bh, S.theta, Fw, &Zw);
    printf("  %s %.1e (%lld quads)", HNAME[3 + v], rel_max_err(Fw, Fs, 2 * n), (long long)H[v].bh.nquad);
  }
  atree_build_omp(&A, Y, n, m, D); atree_centers_omp(&A); walk_omp(&A.bh, S.theta, Fw, &Zw);
  printf("  A-omp %.1e (%lld quads)\n", rel_max_err(Fw, Fs, 2 * n), (long long)A.bh.nquad);

  const int P[] = {1, 2, 4, 8, 16};
  double bc[5][NH], W[5][3];
  double (*SB)[64] = xalloc(NH * 64 * sizeof(double)), SW[3][64], *tmp = xalloc(64 * sizeof(double));
  for (int pi = 0; pi < 5; pi++) {
    omp_set_num_threads(P[pi]);
    for (int r = 0; r < reps; r++) {
      for (int v = 0; v < NH; v++) {
        flush_caches();
        double t0 = now();
        switch (v) {
          case 0: ftree_build_radix(&F[0], Y, n, L, m); ftree_centers_omp(&F[0]); break;
          case 1: ftree_build_atomic(&F[1], Y, n, L, m); ftree_centers_omp(&F[1]); break;
          case 2: atree_build_omp(&A, Y, n, m, D); atree_centers_omp(&A); break;
          default: hybrid_build(&H[v - 3], &HI[v - 3], Y, n, m, D, L0[v - 3], FULL[v - 3]);
                   hybrid_centers(&H[v - 3], &HI[v - 3]);
        }
        SB[v][r] = now() - t0;
      }
      double t0 = now(); walk_omp(&F[0].bh, S.theta, Fw, &Zw); SW[0][r] = now() - t0;
      t0 = now(); walk_omp(&A.bh, S.theta, Fw, &Zw); SW[1][r] = now() - t0;
      t0 = now(); walk_omp(&H[1].bh, S.theta, Fw, &Zw); SW[2][r] = now() - t0;
    }
    for (int v = 0; v < NH; v++) { memcpy(tmp, SB[v], (size_t)reps * 8); bc[pi][v] = med(tmp, reps); }
    for (int v = 0; v < 3; v++) { memcpy(tmp, SW[v], (size_t)reps * 8); W[pi][v] = med(tmp, reps); }
  }
  printf("build + centers, ms (median of %d, caches flushed before each)\n   p |", reps);
  for (int v = 0; v < NH; v++) printf(" %10s", HNAME[v]);
  printf("\n");
  for (int pi = 0; pi < 5; pi++) {
    printf("  %2d |", P[pi]);
    for (int v = 0; v < NH; v++) printf(" %10.2f", 1e3 * bc[pi][v]);
    printf("\n");
  }
  printf("whole repulsion, ms (best build of each family + its walk):\n   p |   fixed            | adaptive          | hybrid\n");
  for (int pi = 0; pi < 5; pi++) {
    double f = fmin(bc[pi][0], bc[pi][1]), h = bc[pi][3];
    int hv = 3;
    for (int v = 4; v < NH; v++) if (bc[pi][v] < h) { h = bc[pi][v]; hv = v; }
    printf("  %2d | %6.2f + %7.2f = %7.2f | %6.2f + %7.2f = %7.2f | %6.2f + %7.2f = %7.2f (%s)\n", P[pi],
           1e3 * f, 1e3 * W[pi][0], 1e3 * (f + W[pi][0]), 1e3 * bc[pi][2], 1e3 * W[pi][1], 1e3 * (bc[pi][2] + W[pi][1]),
           1e3 * h, 1e3 * W[pi][2], 1e3 * (h + W[pi][2]), HNAME[hv]);
  }
  return 0;
}
