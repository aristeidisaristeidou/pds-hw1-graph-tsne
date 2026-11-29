# PDS 2026, Homework 1 -- ένα εκτελέσιμο ανά έκδοση, όλα στο build/.
#
#   make              χτίζει κάθε έκδοση που έχει αρχεία στο src/<έκδοση>/
#   make seq          build/tsne_seq        (gcc)
#   make pthreads     build/tsne_pthreads   (gcc -pthread)
#   make openmp       build/tsne_openmp     (gcc -fopenmp)
#   make cilk         build/tsne_cilk       (OpenCilk clang -fopencilk)
#   make seq_clang    build/tsne_seq_clang  (το σειριακό με clang: βάση για το speedup του Cilk)
#   make pthreads_prof build/tsne_pthreads_prof (Pthreads με χρόνους ανά thread, -DTSNE_PROFILE)
#   make pool_bench   build/pool_bench      (κόστος άδειας δουλειάς / barrier / create-join)
#   make crossover    build/crossover_<έκδοση> (κάτω από ποιο n κερδίζει το ακριβές O(n^2))
#   make dump_stages  build/dump_stages_<έκδοση> (beta, cond, P, Fattr: πού γεννιέται μια διαφορά)
#   make calibrate    build/calibrate       (τι μπορεί το μηχάνημα)
#   make info         compilers και σημαίες
#   make clean
#
# Κάθε εκτελέσιμο = src/common/*.c + src/<έκδοση>/*.c + ο αναγνώστης του starter
# (starter/data.c). Τα κοινά αρχεία μεταγλωττίζονται χωριστά για κάθε έκδοση, με τον
# δικό της compiler και τις δικές της σημαίες.
#
# Αλλαγή από τη γραμμή εντολών, π.χ.:  make openmp OPT="-O0 -g"

CC        := gcc
CILK_HOME ?= /opt/opencilk-3.0.0
CILKCC    := $(CILK_HOME)/bin/clang

OPT  ?= -O3 -march=native
# Να ενώνονται πολλαπλασιασμός και πρόσθεση σε μία εντολή (FMA), και όταν είναι γραμμένα
# ως χωριστές εντολές AVX2. Ο gcc το κάνει ήδη (προεπιλογή του με -std=gnu11)· ο clang
# (OpenCilk) όχι, και το walk του έβγαινε 12% πιο αργό. Ρητά εδώ, ώστε όλες οι εκδόσεις
# να κάνουν τις ίδιες πράξεις.
CONTRACT ?= -ffp-contract=fast
# Μόνο για τις γραμμές `#pragma omp simd` (ακριβές O(n^2)): διανυσματοποίηση, όχι threads.
# Χωρίς αυτό ο compiler τις αγνοεί σιωπηλά.
SIMD ?= -fopenmp-simd
WARN ?= -Wall -Wextra
STD  ?= -std=gnu11

MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

CPPFLAGS := -Isrc/common -Istarter $(MATIO_CFLAGS)
CFLAGS   := $(STD) $(OPT) $(CONTRACT) $(SIMD) $(WARN)
LDLIBS   := $(MATIO_LIBS) -lm

VERSIONS := seq pthreads openmp cilk

CC_seq      := $(CC)
CC_pthreads := $(CC)
CC_openmp   := $(CC)
CC_cilk     := $(CILKCC)

FLAGS_seq      := -DFIXED_TREE   # το fixed δέντρο υπάρχει μόνο εδώ (σύγκριση στο report)
FLAGS_pthreads := -pthread -DTSNE_HAVE_OVERLAP   # -overlap (src/pthreads/overlap.c)
FLAGS_openmp   := -fopenmp
FLAGS_cilk     := -fopencilk -DTSNE_HAVE_OVERLAP   # -overlap (src/cilk/overlap.c)

# Μόνο για το src/common/bisect.c: επιτρέπουν στον compiler διανυσματική exp/log (η
# libmvec της glibc) στη διχοτόμηση του β. Όχι σε όλο το πρόγραμμα, γιατί η
# -ffast-math αλλάζει τους κανόνες των πράξεων (π.χ. θεωρεί ότι δεν υπάρχουν άπειρα).
FAST_seq      := -ffast-math
FAST_pthreads := -ffast-math
FAST_openmp   := -ffast-math
FAST_cilk     := -ffast-math -fveclib=libmvec

# Κοινά για κάθε έκδοση: ο driver, οι έλεγχοι, και ο αναγνώστης αρχείων του starter.
COMMON_SRC := $(wildcard src/common/*.c) starter/data.c

# Οι εκδόσεις που έχουν έστω ένα αρχείο: αυτές χτίζει το σκέτο `make`.
READY := $(foreach v,$(VERSIONS),$(if $(wildcard src/$(v)/*.c),$(v)))

.PHONY: all info clean calibrate seq_clang pthreads_prof pool_bench crossover embed dump_stages $(VERSIONS)
all: $(READY)
ifeq ($(strip $(READY)),)
	@echo "Nothing to build yet: add .c files under src/seq, src/pthreads, src/openmp, src/cilk."
endif

# Ο κανόνας γράφεται μία φορά και επαναλαμβάνεται για κάθε έκδοση ($(1) = seq, openmp...).
# Όποιο αρχείο του src/seq/ λείπει από μια έκδοση, το παίρνει από το σειριακό: έτσι μια
# έκδοση γράφεται φάση-φάση και τρέχει από την αρχή. (Τα $$ είναι επειδή το κείμενο
# περνά δύο φορές από το make.)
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

# Το σειριακό, χτισμένο με τον compiler του OpenCilk (clang) και τις ίδιες σημαίες: η βάση για
# το speedup του Cilk, ώστε να μη χρεώνεται στο Cilk ό,τι οφείλεται στον compiler.
SRC_seq_clang := $(COMMON_SRC) $(wildcard src/seq/*.c)
OBJ_seq_clang := $(patsubst %.c,build/seq_clang/%.o,$(SRC_seq_clang))
seq_clang: build/tsne_seq_clang
build/tsne_seq_clang: $(OBJ_seq_clang)
	$(CILKCC) -o $@ $^ $(LDLIBS)
build/seq_clang/%.o: %.c
	@mkdir -p $(@D)
	$(CILKCC) $(CPPFLAGS) $(CFLAGS) $(FLAGS_seq) -MMD -MP -c -o $@ $<
build/seq_clang/src/common/bisect.o: CFLAGS += $(FAST_cilk)
-include $(OBJ_seq_clang:.o=.d)

# Τα Pthreads με τη μέτρηση ανά thread και φάση (src/pthreads/pool.c, -DTSNE_PROFILE): ίδιος
# κώδικας, ίδιες σημαίες, συν μερικές χρονομετρήσεις ανά δουλειά. Χωριστό εκτελέσιμο, ώστε οι
# κανονικές μετρήσεις να μην έχουν ούτε αυτό το μικρό κόστος.
SRC_pthreads_prof := $(SRC_pthreads)
OBJ_pthreads_prof := $(patsubst %.c,build/pthreads_prof/%.o,$(SRC_pthreads_prof))
pthreads_prof: build/tsne_pthreads_prof
build/tsne_pthreads_prof: $(OBJ_pthreads_prof)
	$(CC) -pthread -o $@ $^ $(LDLIBS)
build/pthreads_prof/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLAGS_pthreads) -DTSNE_PROFILE -MMD -MP -c -o $@ $<
build/pthreads_prof/src/common/bisect.o: CFLAGS += $(FAST_pthreads)
-include $(OBJ_pthreads_prof:.o=.d)

# «Κάτω από ποιο n κερδίζει το ακριβές»: scripts/crossover.c με τα object files κάθε έκδοσης
# (χωρίς το main.o), build/crossover_<έκδοση>.
crossover: $(foreach v,$(READY),build/crossover_$(v))
define CROSSOVER_RULE
build/crossover_$(1): scripts/crossover.c $$(filter-out build/$(1)/src/common/main.o,$$(OBJ_$(1)))
	$$(CC_$(1)) $$(CPPFLAGS) $$(CFLAGS) $$(FLAGS_$(1)) -o $$@ $$^ $$(LDLIBS)
endef
$(foreach v,$(VERSIONS),$(eval $(call CROSSOVER_RULE,$(v))))

# Η προαιρετική εικόνα της εκφώνησης: scripts/embed.c (επαναλήψεις του t-SNE από το Y0) με τα object
# files κάθε έκδοσης (χωρίς το main.o), όπως το crossover· build/embed_<έκδοση>.
embed: $(foreach v,$(READY),build/embed_$(v))
define EMBED_RULE
build/embed_$(1): scripts/embed.c $$(filter-out build/$(1)/src/common/main.o,$$(OBJ_$(1)))
	$$(CC_$(1)) $$(CPPFLAGS) $$(CFLAGS) $$(FLAGS_$(1)) -o $$@ $$^ $$(LDLIBS)
endef
$(foreach v,$(VERSIONS),$(eval $(call EMBED_RULE,$(v))))

# Τα ενδιάμεσα αποτελέσματα (beta, cond, P, Fattr) μιας έκδοσης: σε ποιο βήμα γεννιέται μια
# διαφορά ανάμεσα σε δύο εκδόσεις (scripts/dump_stages.c). Και για το seq_clang.
dump_stages: $(foreach v,$(READY) seq_clang,build/dump_stages_$(v))
define DUMP_RULE
build/dump_stages_$(1): scripts/dump_stages.c $$(filter-out build/$(1)/src/common/main.o,$$(OBJ_$(1)))
	$(2) $$(CPPFLAGS) $$(CFLAGS) $(3) -o $$@ $$^ $$(LDLIBS)
endef
$(foreach v,$(VERSIONS),$(eval $(call DUMP_RULE,$(v),$$(CC_$(v)),$$(FLAGS_$(v)))))
$(eval $(call DUMP_RULE,seq_clang,$(CILKCC),$(FLAGS_seq)))

# Πόσο κοστίζει μια άδεια δουλειά της δεξαμενής, ένα barrier, και ένα pthread_create/join
# (σημείο 1 του σχεδίου των Pthreads).
pool_bench: build/pool_bench
build/pool_bench: scripts/pool_bench.c src/pthreads/pool.c src/pthreads/pool.h src/common/check.c
	@mkdir -p build
	$(CC) $(CPPFLAGS) -Isrc/pthreads $(CFLAGS) -pthread -o $@ scripts/pool_bench.c src/pthreads/pool.c src/common/check.c -lm

# Τι μπορεί το μηχάνημα (εύρος ζώνης μνήμης, αριθμητική) ανά αριθμό threads.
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
