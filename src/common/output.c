/* output.c -- αποθήκευση των αποτελεσμάτων (βλ. tsne.h). Δεν χρονομετρείται.
 * Δυαδικά αρχεία και όχι κείμενο: μικρότερα, και χωρίς απώλεια ψηφίων, οπότε
 * δύο εκδόσεις μπορούν να συγκριθούν bit προς bit. */
#include "tsne.h"
#include <stdio.h>
#include <string.h>

/* Ανοίγει για γράψιμο το <dir>/<graph>.<what>. */
static FILE *open_out(const char *dir, const char *graph, const char *what) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s.%s", dir, graph, what);
  FILE *f = fopen(path, "wb");
  if (!f) fprintf(stderr, "cannot write %s\n", path);
  return f;
}

/* Γράφει len doubles όπως είναι στη μνήμη. 0 αν πέτυχε, αλλιώς -1. */
static int write_doubles(const char *dir, const char *graph, const char *what,
                         const double *x, int64_t len) {
  FILE *f = open_out(dir, graph, what);
  if (!f) return -1;
  size_t written = fwrite(x, sizeof *x, (size_t)len, f);
  return (fclose(f) == 0 && written == (size_t)len) ? 0 : -1;
}

int save_outputs(const char *dir, const char *base, int64_t n, const double *beta,
                 const double *Fattr, const double *Frep, double Z) {
  const char *graph = strrchr(base, '/');          /* data/<graph> -> <graph> */
  graph = graph ? graph + 1 : base;

  if (write_doubles(dir, graph, "beta.bin", beta, n)) return -1;
  if (write_doubles(dir, graph, "Fattr.bin", Fattr, 2 * n)) return -1;
  if (write_doubles(dir, graph, "Frep.bin", Frep, 2 * n)) return -1;
  FILE *f = open_out(dir, graph, "Z.txt");
  if (!f) return -1;
  fprintf(f, "%.17g\n", Z);   /* 17 ψηφία: αρκούν για να ξαναδιαβαστεί ακριβώς το ίδιο double */
  if (fclose(f)) return -1;
  printf("saved beta, Fattr, Frep, Z in %s/%s.*\n", dir, graph);
  return 0;
}
