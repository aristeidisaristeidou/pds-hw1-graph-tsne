/* Μετρά πόσα threads δημιουργούνται: τυλίγει το pthread_create (LD_PRELOAD). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
static long count;
static void report(void) { fprintf(stderr, "pthread_create calls: %ld\n", count); }
int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *arg) {
  static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
  if (!real) { real = dlsym(RTLD_NEXT, "pthread_create"); atexit(report); }
  __atomic_fetch_add(&count, 1, __ATOMIC_RELAXED);
  return real(t, a, f, arg);
}
