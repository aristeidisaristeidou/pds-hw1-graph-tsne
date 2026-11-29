/* Shared by the prototypes in this folder (NOT part of the repository). */
#define _POSIX_C_SOURCE 200112L
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* best of 21 runs */
#define TIME(best, ...) do { best = 1e30; for (int r_ = 0; r_ < 21; r_++) { double t0_ = now(); __VA_ARGS__; double t_ = now() - t0_; if (t_ < best) best = t_; } } while (0)
static const int PS[] = {1, 2, 4, 8, 16};
