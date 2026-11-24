# PDS 2026, Homework 1 -- one binary per version, all in build/.
#
#   make              build every version that has sources in src/<version>/
#   make seq          build/tsne_seq        (gcc)
#   make pthreads     build/tsne_pthreads   (gcc -pthread)
#   make openmp       build/tsne_openmp     (gcc -fopenmp)
#   make cilk         build/tsne_cilk       (OpenCilk clang -fopencilk)
#   make info         show the compilers and flags in use
#   make clean
#
# Each binary is built from src/common/*.c + src/<version>/*.c + the starter's
# reader (starter/data.c). The common files are compiled once per version, with
# that version's compiler and flags.
#
# Override on the command line, e.g.:  make openmp OPT="-O0 -g"

CC        := gcc
CILK_HOME ?= /opt/opencilk-3.0.0
CILKCC    := $(CILK_HOME)/bin/clang

OPT  ?= -O3 -march=native
# Only for the `#pragma omp simd` lines (the exact O(n^2) sum): no threads.
SIMD ?= -fopenmp-simd
WARN ?= -Wall -Wextra
STD  ?= -std=gnu11

MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

CPPFLAGS := -Isrc/common -Istarter $(MATIO_CFLAGS)
CFLAGS   := $(STD) $(OPT) $(SIMD) $(WARN)
LDLIBS   := $(MATIO_LIBS) -lm

VERSIONS := seq pthreads openmp cilk

CC_seq      := $(CC)
CC_pthreads := $(CC)
CC_openmp   := $(CC)
CC_cilk     := $(CILKCC)

FLAGS_seq      :=
FLAGS_pthreads := -pthread
FLAGS_openmp   := -fopenmp
FLAGS_cilk     := -fopencilk

# Only src/common/bisect.c gets these: they let the compiler use a vector
# exp/log (glibc's libmvec) in the bisection for beta.
FAST_seq      := -ffast-math
FAST_pthreads := -ffast-math
FAST_openmp   := -ffast-math
FAST_cilk     := -ffast-math -fveclib=libmvec

# Shared by every version. Remove starter/data.c if you write your own reader.
COMMON_SRC := $(wildcard src/common/*.c) starter/data.c

# Versions that have at least one source file: these are what `make` builds.
READY := $(foreach v,$(VERSIONS),$(if $(wildcard src/$(v)/*.c),$(v)))

.PHONY: all info clean calibrate $(VERSIONS)
all: $(READY)
ifeq ($(strip $(READY)),)
	@echo "Nothing to build yet: add .c files under src/seq, src/pthreads, src/openmp, src/cilk."
endif

# A version that does not have one of the files of src/seq/ yet uses the
# sequential one (so a version can be written phase by phase and still run).
define VERSION_RULES
SRC_$(1) := $$(COMMON_SRC) $$(wildcard src/$(1)/*.c) \
            $$(filter-out $$(patsubst src/$(1)/%,src/seq/%,$$(wildcard src/$(1)/*.c)),$$(wildcard src/seq/*.c))
OBJ_$(1) := $$(patsubst %.c,build/$(1)/%.o,$$(SRC_$(1)))

$(1): $$(if $$(wildcard src/$(1)/*.c),build/tsne_$(1),nosrc-$(1))

build/tsne_$(1): $$(OBJ_$(1))
	$$(CC_$(1)) $$(FLAGS_$(1)) -o $$@ $$^ $$(LDLIBS)

build/$(1)/%.o: %.c
	@mkdir -p $$(@D)
	$$(CC_$(1)) $$(CPPFLAGS) $$(CFLAGS) $$(FLAGS_$(1)) -MMD -MP -c -o $$@ $$<

build/$(1)/src/common/bisect.o: CFLAGS += $$(FAST_$(1))

-include $$(OBJ_$(1):.o=.d)
endef
$(foreach v,$(VERSIONS),$(eval $(call VERSION_RULES,$(v))))

# What the machine can do (memory bandwidth, arithmetic) against the threads.
calibrate: build/calibrate
build/calibrate: scripts/calibrate.c
	@mkdir -p build
	$(CC) $(STD) $(OPT) $(WARN) -fopenmp -o $@ $<

nosrc-%:
	@echo "No source files in src/$*/ yet."; false

info:
	@echo "gcc      : $$($(CC) --version | head -1)"
	@echo "OpenCilk : $$($(CILKCC) --version 2>/dev/null | head -1 || echo 'not found at $(CILKCC)')"
	@echo "CFLAGS   : $(CFLAGS)"
	@echo "LDLIBS   : $(LDLIBS)"
	@echo "ready    : $(if $(strip $(READY)),$(READY),none)"

clean:
	rm -rf build
