# Standalone bucket-fill benchmark for the GPU NFS sieve feasibility probe.
# No CADO, no msieve, no GMP. Builds or loads factor bases directly.
# Pattern copied from ~/msieve-s/gerbicz_bench/Makefile, which worked well.

# Declared here, at the top, because it must not end up attached to whatever
# rule happens to come first. Without it GNU make takes the default goal from
# the first explicit rule in the file -- `$(OBJS) $(TEST_OBJS): $(DEFS_STAMP)
# ...` further down -- whose first word is bench_main.o. A bare `make` then
# compiled ONE object file, printed nothing alarming and exited 0, while
# `bench` kept whatever binary was already on disk. That is indistinguishable
# from a successful incremental build unless you check the binary's mtime, and
# it silently invalidates any A/B measured right after it: the "new" binary is
# the old one. Found 2026-08-25 (RESULTS finding 75), where it turned a real
# -12.6% apply win into a flat result that was very nearly written off.
.DEFAULT_GOAL := all

NVCC      ?= nvcc
CC        ?= gcc
CXX       ?= g++

# sm_120 native (RTX 5070, Blackwell consumer), sm_86 native (RTX 3090/A10).
# PTX fallback is compute_80, NOT compute_89: the driver only JITs PTX to a
# target >= the virtual arch, so a compute_89 fallback cannot load on any
# Ampere card at all -- the previous default was unrunnable on a 3090.
# sm_80 is native, not PTX: the A100 is a comparison target (RESULTS.md finding
# 50), and JIT-ing the whole module from PTX on first load costs seconds on a
# cold ~/.nv/ComputeCache -- far more than the ~170-220 ms of module load that
# finding 48's --reps 100 floor is calibrated against, and it recurs every
# process start if the cache is disabled or evicted.
#
# sm_80 was the floor at the tuning level, but not at the instruction one. The
# only warp intrinsics used are __syncwarp, __shfl{,_up}_sync and
# __ballot_sync (k_apply's threshold scan), which all long predate Ampere --
# but k_fill_l1's, k_fill_l2's AND k_apply's __launch_bounds__(512, 3) target
# 1536 threads/SM and 3 x 33 KB of shared memory, which are Ampere-and-later
# tuning numbers. k_apply acquired that annotation on 2026-08-25 (RESULTS
# finding 75); its opt-in per-block shared-memory LIMIT is still queried from
# the selected device at runtime rather than hardcoded, but the three-block
# occupancy target it now carries is not. sm_75 still compiles with ptxas
# warning that .minnctapersm is out of range -- on k_fill_l1, k_fill_l2 AND
# k_apply (STATUS.md item 15).
#
# CORRECTED 2026-09-12. An earlier version of this comment said k_apply does
# NOT trip that warning on either Turing or Pascal, citing real GTX 1080 and
# RTX 2080 Ti hardware 2026-09-09. The PASCAL half is right; the TURING half
# is wrong. Compiling bench_kernels.cu for sm_75 alone emits 12 of these
# warnings, NINE of them k_apply template instantiations, under BOTH nvcc
# 13.4 and nvcc 12.8.93 -- 12.8.93 being the toolkit the original claim was
# measured under, so this is not a toolchain difference. The arithmetic says
# it has to: __launch_bounds__(512, 3) asks for 1536 resident threads/SM and
# Turing caps at 1024. sm_86/89 permit exactly 1536, which is why every other
# target in the default list is silent.
#
# The Pascal half is worth keeping for the reason behind it: sm_61 emits NO
# .minnctapersm warning at all -- not even on the fill kernels -- because
# Pascal's 2048 threads/SM clears the 1536 target outright.
#
# What the warning costs is the occupancy HINT, not correctness: ptxas drops
# .minnctapersm and schedules k_apply on its own heuristic. sm_75's
# correctness qualification below is unaffected -- but sm_75 is NOT
# occupancy-tuned, and what k_apply's Turing throughput is without the
# annotation has never been measured.
#
# sm_61 and sm_75 are QUALIFIED on real hardware
# (STATUS.md item 15: correctness-matched against the RTX 3090/4090, same
# relation counts, same split/dead/stuck candidates); sm_50/52/60/70 below are
# NOT -- added because nvcc accepts them, not because a card confirmed them.
#
# sm_70 and below are a harder floor: CUDA 13 dropped Maxwell/Pascal/Volta
# outright, confirmed 2026-09-09 by direct compile test against real nvcc
# 13.0 in a k8s pod -- `nvcc fatal: Unsupported gpu architecture 'compute_70'`
# (and the same for 50/52/60/61). Only sm_75-and-later compiles under the
# CUDA 13.2/13.3 line this project's canonical build uses, which is why
# GPU_ARCH_all stops at sm_75 rather than reaching down to sm_50. Building
# for sm_50/52/60/61/70 needs CUDA <= 12.8 (confirmed the same day against
# real nvcc 12.8.93: all five compile, deprecation warning only) -- use
# `make GPU_ARCH=full` on a toolchain that old, not this default target.
# Split into a shared SASS list and the PTX-fallback suffix so GPU_ARCH_full
# below can compose from GPU_ARCH_all_SASS instead of re-spelling it -- one
# list to update when a target joins or leaves the fat binary, not two.
GPU_ARCH_all_SASS := -gencode arch=compute_120,code=sm_120 \
                      -gencode arch=compute_90,code=sm_90 \
                      -gencode arch=compute_89,code=sm_89 \
                      -gencode arch=compute_86,code=sm_86 \
                      -gencode arch=compute_80,code=sm_80 \
                      -gencode arch=compute_75,code=sm_75
GPU_ARCH_PTX_FALLBACK := -gencode arch=compute_80,code=compute_80
GPU_ARCH_all := $(GPU_ARCH_all_SASS) $(GPU_ARCH_PTX_FALLBACK)

# A second, opt-in fat-binary set (`make GPU_ARCH=full`): every target above
# plus sm_50/52/60/61/70, sm_50 through sm_120 in one binary. Needs CUDA <=
# 12.8: CUDA 13 hard-rejects sm_50/52/60/61/70 outright (see the
# sm_70-and-below note above) -- verified 2026-09-09 that nvcc 12.8.93 alone
# accepts the WHOLE span (sm_90/sm_120 are not a 12.8 problem, only
# sm_50/52/60/61/70 under 13.x are). Only sm_61 and sm_75 are
# hardware-qualified (STATUS.md item 15); sm_50/52/60/70 are untested --
# included because nvcc accepts them, not because a card confirmed them.
# Carries the same PTX floor as GPU_ARCH_all, for the same
# forward-compatibility reason.
GPU_ARCH_full := $(GPU_ARCH_all_SASS) \
                 -gencode arch=compute_70,code=sm_70 \
                 -gencode arch=compute_61,code=sm_61 \
                 -gencode arch=compute_60,code=sm_60 \
                 -gencode arch=compute_52,code=sm_52 \
                 -gencode arch=compute_50,code=sm_50 \
                 $(GPU_ARCH_PTX_FALLBACK)

# `make GPU_ARCH=native` builds only for the card in this machine,
# `make GPU_ARCH=86` cross-builds for a named one (bare compute capability, no
# "sm_" and no dot), `make GPU_ARCH=full` builds sm_50 through sm_120 in one
# binary (needs CUDA <= 12.8, see GPU_ARCH_full above), and the default
# builds the portable sm_75-and-later fat binary.
#
# Named GPU_ARCH, not ARCH: ARCH is exported by kernel-build and cross-compile
# shells and by some CI images, and make imports the environment, so an inherited
# ARCH=x86_64 would silently retarget the build to compute_x86_64.
#
# Measured on bench_kernels.cu, which is the entire build -- bench_main.cu is
# 2.5 s and the C files are noise. Re-measured 2026-08-20; the numbers below
# REPLACE a table taken 2026-08-11, which predated the 4-limb/ECM cofactor
# dispatch and understated a default build by 3.5x. See STATUS.md item 16.
#
#                              CF_LMAX=3   CF_LMAX=4 (default)
#     sm_120 alone                 277 s         754 s
#     sm_80 alone                   15 s          26 s
#     six targets, -t 0               --         750 s   <- measured here
#
# Two conclusions, and only the second one changed. ptxas on sm_120 is ~29x
# slower than on sm_80 and swamps everything else, so the six-target fat build
# costs no more than its slowest target alone (750 s vs 754 s): -t 0 is doing
# its job, adding sm_90 was free, and dropping targets buys nothing. Keep the
# fat binary here. GPU_ARCH=native is the real win on an Ampere or Ada host,
# where it drops sm_120 and takes the build to well under a minute.
#
# GPU_ARCH_all is SEVEN targets today, not six: sm_75 joined it 2026-09-09,
# after this table was measured, and was not re-timed. The conclusion above
# ("adding a target was free, sm_120 alone dominates") is almost certainly
# still true -- sm_75 is a cheap ptxas target, cheaper than sm_90 was -- but
# that is inference from the same mechanism, not a re-measurement, and this
# table is not evidence for a seven-target default until someone re-times it.
#
# What changed is the CAUSE. The 4th cofactor limb costs sm_120 2.72x, and
# that -- not the target list -- is why a full build now takes ~12.5 min. For
# iteration on a Blackwell host, CF_LMAX=3 is 277 s and still shippable (see
# the CF_LMAX block below). Why ptxas scales this way is unsolved; STATUS.md
# item 16 carries the open experiment.
# DEFAULT IS native (changed 2026-12-31, Kyle's call): building for a card you
# do not have is a near-zero use case, and the saving is real off Blackwell --
# sm_80 alone is 26 s against 750 s for the fat set, ~29x. On a Blackwell host
# it saves almost nothing (sm_120 alone dominates ptxas either way), so this is
# a change for Ampere/Ada hosts and for anyone building on a rental.
#
# The one build that still NEEDS the fat set is the NFS@Home handoff: Greg's
# clients run on volunteers' cards, so that build must pass GPU_ARCH=all
# explicitly. See GPU_ARCH_FAT_REMINDER below -- a non-fat build says so.
GPU_ARCH ?= native

# Did GPU_ARCH come from the line above, or from the user? $(origin) reports
# "file" ONLY for this file's own default; a command line or environment
# setting reports those instead. The distinction matters at detection failure:
# the DEFAULT must fall back to the portable set so a GPU-less build still
# works (this project has compiled in k8s pods with no card -- that is how
# CUDA 13's compute_70 rejection was confirmed), while an EXPLICIT
# GPU_ARCH=native must fail loudly, because the user named a specific target
# that this build cannot determine.
GPU_ARCH_DEFAULTED := $(filter file,$(origin GPU_ARCH))

# Goals that compile no CUDA -- see the guard in the native branch below. An
# EMPTY goal list means the default goal (`all`), which DOES need nvcc.
GPU_ARCH_NO_NVCC_GOALS := clean fbgen sqgentest normscan symcheck symcheck-gate \
                          fbgencheck sqgencheck walkcheck chunksimcheck
GPU_ARCH_NEEDS_NVCC := $(strip $(if $(MAKECMDGOALS),\
                         $(filter-out $(GPU_ARCH_NO_NVCC_GOALS),$(MAKECMDGOALS)),1))

ifeq ($(GPU_ARCH),all)
NVCC_ARCH := $(GPU_ARCH_all)
else
ifeq ($(GPU_ARCH),native)
ifeq ($(GPU_ARCH_NEEDS_NVCC),)
# No CUDA in this build, so do not probe the driver and leave NVCC_ARCH unset:
# nothing expanding it is a prerequisite of these goals. `make clean` and the
# C-only tools promised never to touch the driver, and that promise used to
# hold for free because the default was `all`; once the default became native
# it needs saying (finding 53 -- probing is not free during a job).
NVCC_ARCH :=
else
# Detected explicitly rather than via nvcc's -arch=native, which does not fail
# when it cannot see a GPU: it warns and silently builds for the toolkit default,
# yielding a binary that will not load on the card you meant to target.
#
# The digit check is not paranoia. nvidia-smi prints its errors to STDOUT, not
# stderr -- an old driver that does not know the compute_cap query field answers
# `Field "compute_cap" is not a valid field to query.` on fd 1, which sails past
# 2>/dev/null and past any test for emptiness, and would land inside the gencode
# flag. Evaluated here rather than at file scope so that `make clean`, `make
# fbgen` and the default fat build never spawn nvidia-smi at all; probing the
# driver is not free while a job is running (finding 53).
GPU_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
                  | head -1 | tr -d .)
GPU_CC_VALID := $(shell echo '$(GPU_CC)' | grep -qxE '[0-9]+' && echo yes)
ifneq ($(GPU_CC_VALID),yes)
ifeq ($(GPU_ARCH_DEFAULTED),)
$(error GPU_ARCH=native: no usable compute capability from nvidia-smi (got "$(GPU_CC)"). Pass GPU_ARCH=<cc>, e.g. GPU_ARCH=86, or GPU_ARCH=all)
else
$(warning no GPU visible to nvidia-smi (got "$(GPU_CC)"), so the default GPU_ARCH=native cannot resolve -- building the portable sm_75+ fat binary instead. Pass GPU_ARCH=<cc> or GPU_ARCH=all to choose explicitly.)
NVCC_ARCH := $(GPU_ARCH_all)
endif
else
NVCC_ARCH := -gencode arch=compute_$(GPU_CC),code=sm_$(GPU_CC)
endif
endif
else
ifeq ($(GPU_ARCH),full)
# sm_50-through-sm_120 fat binary -- see GPU_ARCH_full above. Needs CUDA <=
# 12.8: CUDA 13 hard-rejects sm_50/52/60/61/70 with "Unsupported gpu
# architecture", confirmed 2026-09-09 against real nvcc 13.0; nvcc 12.8.93
# accepts all of them.
#
# Skipped when every requested goal is `clean` -- clean touches no
# compiler at all, and build_windows.bat's own `clean` argument bypasses
# all GPU_ARCH logic the same way (its `clean` check runs before arch
# parsing even begins). A bare `make GPU_ARCH=full clean` should not need a
# working nvcc. $(MAKECMDGOALS) empty means no goal was named on the
# command line, i.e. the default goal (`all`, which does need nvcc) runs.
GPU_ARCH_FULL_NEEDS_NVCC := $(strip $(if $(MAKECMDGOALS),$(filter-out clean,$(MAKECMDGOALS)),1))
ifneq ($(GPU_ARCH_FULL_NEEDS_NVCC),)
# override, not plain :=, on all three: a command-line NVCC_MAJOR=/
# NVCC_MAJOR_VALID=/NVCC_TOO_NEW= would otherwise take precedence over the
# assignment below (GNU Make command-line variables always win over a
# simple in-makefile assignment) and could silently defeat this gate.
override NVCC_MAJOR := $(shell $(NVCC) --version 2>/dev/null | grep -oE 'release [0-9]+' | grep -oE '[0-9]+')
override NVCC_MAJOR_VALID := $(shell echo '$(NVCC_MAJOR)' | grep -qxE '[0-9]+' && echo yes)
ifneq ($(NVCC_MAJOR_VALID),yes)
$(error GPU_ARCH=full: could not read nvcc's version (got "$(NVCC_MAJOR)" from `$(NVCC) --version`))
endif
override NVCC_TOO_NEW := $(shell [ $(NVCC_MAJOR) -ge 13 ] && echo yes)
ifeq ($(NVCC_TOO_NEW),yes)
$(error GPU_ARCH=full needs CUDA <= 12.8 -- $(NVCC) reports release $(NVCC_MAJOR).x, and CUDA 13 dropped Maxwell/Pascal/Volta outright (verified 2026-09-09: nvcc 13.0 refuses sm_50/52/60/61/70 with "Unsupported gpu architecture"; nvcc 12.8.93 accepts all of them). Point NVCC at a 12.x toolchain, e.g. the nvidia/cuda:12.8.1-devel-ubuntu22.04 image already used for the cross-GPU qualification in STATUS.md item 15)
endif
endif
NVCC_ARCH := $(GPU_ARCH_full)
else
GPU_ARCH_VALID := $(shell echo '$(GPU_ARCH)' | grep -qxE '[0-9]+' && echo yes)
ifneq ($(GPU_ARCH_VALID),yes)
$(error GPU_ARCH must be all, native, full, or a bare compute capability like 86 or 120 -- got "$(GPU_ARCH)". Not sm_86, not 8.6)
endif
NVCC_ARCH := -gencode arch=compute_$(GPU_ARCH),code=sm_$(GPU_ARCH)
endif
endif
endif

# Say which targets went into the binary, on every real build. One line, and it
# is the only thing standing between a native build and an NFS@Home handoff:
# Greg's clients run on volunteers' cards, so HIS build needs GPU_ARCH=all, and
# since the default became native a plain `make` no longer provides it. $(info),
# not $(warning) -- a build that emits the word "warning" trips the project's
# own "0 errors+warnings" build checks. Skipped for a bare `clean`, matching
# GPU_ARCH_FULL_NEEDS_NVCC's reasoning.
ifneq ($(GPU_ARCH_NEEDS_NVCC),)
# Branch on the RESOLVED flags, not on $(GPU_ARCH): the default falls back to
# the fat set when no GPU is visible, and a banner keyed on the request would
# then call a portable binary "NOT portable" -- describing what was asked for
# instead of what is in the file.
ifeq ($(NVCC_ARCH),$(GPU_ARCH_all))
$(info build targets: sm_75..sm_120 fat binary -- portable, ship this one)
else
ifeq ($(NVCC_ARCH),$(GPU_ARCH_full))
$(info build targets: sm_50..sm_120 fat binary -- portable, needs CUDA <= 12.8)
else
$(info build targets: $(NVCC_ARCH) (GPU_ARCH=$(GPU_ARCH)) -- NOT portable; use GPU_ARCH=all for an NFS@Home handoff)
endif
endif
endif

# Objects carry no record of which -gencode built them, so switching GPU_ARCH
# leaves them "up to date" and the next link silently mixes or mistargets: build
# once with GPU_ARCH=native on the Ada box, then plain `make` for the portable
# binary, and you get sm_89-only objects in a binary that dies on the A100 with
# "no kernel image is available for execution on the device" -- on the machine
# you cannot debug on, while working fine on the build host. Stamp the arch and
# depend on it. The $(shell) rewrites the file only when the value changed, so
# its mtime moves only then and repeat builds stay incremental.
ARCH_STAMP := .arch.stamp
# ONLY when this build actually resolves an arch. For a no-nvcc goal (clean,
# symcheck, fbgen...) NVCC_ARCH is deliberately empty, and this $(shell) runs
# at PARSE time regardless of the goal -- so without the guard `make clean` or
# `make symcheck` truncates the stamp to 0 bytes, moves its mtime past every
# CUDA object, and the next plain `make` re-runs nvcc over every translation
# unit. Stamping $(GPU_ARCH) instead would not do: GPU_ARCH=native is one
# string that resolves to a DIFFERENT arch on a different card, which is the
# drift the stamp exists to catch.
ifneq ($(GPU_ARCH_NEEDS_NVCC),)
$(shell [ "$$(cat $(ARCH_STAMP) 2>/dev/null)" = '$(NVCC_ARCH)' ] || printf '%s' '$(NVCC_ARCH)' > $(ARCH_STAMP))
endif

# Extra -D's for pricing experiments, e.g. make DEFS=-DNORM_CANCEL_TOL=0.0f or
# make DEFS=-DNORM_FAST_LOG2. Nothing in the default build sets this; it exists
# so a variant can be timed without editing a header and forgetting to put it
# back.
#
# STAMPED, for the same reason GPU_ARCH and HAVE_BOINC are: objects carry no
# record of the -D's that built them, so `make DEFS=-DNORM_FAST_LOG2` on an
# existing tree would report everything up to date and link the ACCURATE
# binary -- and the measurement would then report 0% for a switch that was
# never compiled in. The stamp also reaches the run log, since a pricing build
# otherwise stamps the same git description as a shipping one and its relations
# would be indistinguishable from real output.
DEFS      ?=

# Special-q for chunkcheck: enough for the valve to fire and the flush after
# it to be reported. Three flushes at CQ_FLUSH = 131072 records (~67 q each).
CHUNKCHECK_NQ ?= 200
# Curves per round for chunkcheck: enough to push one launch over the valve's
# bound. Raise it on hardware fast enough that 48 stays under.
CHUNKCHECK_CURVES ?= 48

# Widest cofactor the build carries, in 32-bit limbs: 3 = 96-bit residuals,
# 4 = 128-bit. See "cofactor WIDTH" in bench.h.
#
# ITS OWN VARIABLE, NOT A DEFS VALUE, and that distinction is the point. Any
# non-empty DEFS marks a PRICING build: bench refuses to emit relations from
# one, because the -D's it exists for change the norm or the survivor bound and
# a relation file would not say so. CF_LMAX is categorically different -- it
# adds or removes a template instantiation and the cofcheck gate pins the
# output of a 3-limb and a 4-limb run as byte-identical -- so a CF_LMAX=3
# binary is shippable and must not be branded unshippable. Riding on DEFS made
# `make DEFS=-DCF_LMAX=3` build a binary that refused --relations, which is how
# this was found.
#
# Stamped like GPU_ARCH and DEFS, for the same reason: objects carry no record
# of the -D's that built them, so switching the width on an existing tree would
# report everything up to date and link the previous binary.
CF_LMAX ?= 4
ifeq ($(filter 3 4,$(CF_LMAX)),)
$(error CF_LMAX must be 3 (96-bit cofactors) or 4 (128-bit) -- got "$(CF_LMAX)")
endif
CF_LMAX_STAMP := .cflmax.stamp
$(shell [ "$$(cat $(CF_LMAX_STAMP) 2>/dev/null)" = '$(CF_LMAX)' ] || printf '%s' '$(CF_LMAX)' > $(CF_LMAX_STAMP))
CF_LMAX_DEF := -DCF_LMAX=$(CF_LMAX)

# Width of the exact-norm big integer, in 32-bit limbs. 12 = 384 bits. 8 (256)
# was the previous default and covers the quintic/sextic corpus with ~28 bits
# to spare, but a large octic needs 232-292 depending on the q-lattice and dies
# mid-band without them. See "WHY 384 BITS" in bigint.cuh for the measurement
# and for what the extra limbs cost.
#
# ITS OWN VARIABLE, NOT A DEFS VALUE, for the reason spelled out for CF_LMAX
# above: DEFS marks a PRICING build and bench refuses to emit relations from
# one. This changes only the declared width of a magnitude type -- every value
# that fit the narrower build is represented identically in the wider one, and
# trial division loops on bn_top rather than on BN_LIMBS -- so a wider binary
# is shippable and must produce byte-identical relations on any job that ran
# in the narrower one. That equality is the A/B gate for this knob.
#
# Even values only: cf_bn_divmod_u64 steps the limb array in 64-bit pairs.
BN_LIMBS ?= 12
ifeq ($(filter 4 6 8 10 12 14 16,$(BN_LIMBS)),)
$(error BN_LIMBS must be an even limb count in 4..16 -- got "$(BN_LIMBS)")
endif
BN_LIMBS_STAMP := .bnlimbs.stamp
$(shell [ "$$(cat $(BN_LIMBS_STAMP) 2>/dev/null)" = '$(BN_LIMBS)' ] || printf '%s' '$(BN_LIMBS)' > $(BN_LIMBS_STAMP))
CF_LMAX_DEF += -DBN_LIMBS=$(BN_LIMBS)

# Large primes kept per survivor in the trial-division list. See PIPE_K in
# pipeline.cuh for what overrunning it does (detected, slab skipped, yield lost
# -- never a partial record).
#
# ITS OWN VARIABLE, NOT A DEFS VALUE, for the reason spelled out for CF_LMAX
# above: DEFS marks a PRICING build and bench refuses to emit relations from
# one. This changes a capacity, not the arithmetic -- every relation a smaller
# PIPE_K does emit is bit-identical to the same relation from a larger one,
# because a survivor whose list did not fit is dropped rather than recorded
# short -- so a PIPE_K build is shippable and must not be branded otherwise.
#
# It exists mainly so degradecheck.sh can drive the degradation ceiling: a
# small PIPE_K truncates survivors on a real job, which is the only natural
# trigger either soft skip has. That gate wants PIPE_K=8 specifically -- small
# enough to lose ~6% of q on the c183, large enough that the rest still sieve,
# so the ceiling trips with real relations behind it. A smaller value trips it
# too but loses every q, leaving nothing to check. Raising it is legitimate
# too, for
# a job whose mfb admits more large primes than 16; it costs scap*PIPE_K*4 B of
# device memory per side.
#
# THE CEILING IS 32, NOT TD_FMAX's 64, and the gap is deliberate. k_td records
# each survivor's factors into a per-thread slot of TD_FMAX (64) entries that
# holds the special-q AND every small prime AND up to PIPE_K large ones, and
# overrunning THAT is not the soft slab skip this knob's own comment promises
# -- k_cand_stats makes fn > fmax fail the run outright ("these must FAIL the
# run", td.cuh). A PIPE_K anywhere near 64 would therefore convert a documented
# yield loss into a fatal band error. No survivor under a 384-bit norm carries
# 32 large primes above bkthresh, so this bound is not reachable in practice;
# it is here so that raising PIPE_K cannot silently cross into the fatal
# regime. Raising it past 32 means raising TD_FMAX first.
#
# VALIDATED WITH $(filter ...), NOT A $(shell ...) TEST, matching CF_LMAX and
# BN_LIMBS above. $(shell) runs at parse time -- BEFORE the $(error) below
# could reject anything -- so a shell test interpolates the value into a
# command that has already run by the time it is judged, and swallows its own
# diagnostic besides. Pure make never reaches a shell.
PIPE_K ?= 16
PIPE_K_OK := 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 \
             26 27 28 29 30 31 32
# TWO tests, not one $(filter ...). $(filter) matches WORDS, so a multi-word
# value smuggles a legal word past it -- `PIPE_K='2 ] || touch /tmp/x; ['`
# filters to `2`, passes, and reaches the compile recipe intact, where make
# hands the whole string to sh. $(filter-out) inverts the question to "is any
# word NOT allowed", which multi-word junk fails, and $(words) rejects the
# empty and multi-word cases $(filter-out) alone would let through. The two
# knobs above share the single-$(filter) shape and the same hole; they are
# left as they are rather than changed from under an unrelated diff.
ifneq ($(words $(PIPE_K)),1)
$(error PIPE_K must be a single integer in 2..32 -- got "$(PIPE_K)")
endif
ifneq ($(filter-out $(PIPE_K_OK),$(PIPE_K)),)
$(error PIPE_K must be an integer in 2..32 -- got "$(PIPE_K)")
endif
PIPE_K_STAMP := .pipek.stamp
$(shell [ "$$(cat $(PIPE_K_STAMP) 2>/dev/null)" = '$(PIPE_K)' ] || printf '%s' '$(PIPE_K)' > $(PIPE_K_STAMP))
CF_LMAX_DEF += -DPIPE_K=$(PIPE_K)

# Optional BOINC application build.  Keep BOINC dependencies out of the default
# executable; HAVE_BOINC=1 adds the compile-time API gate and the libraries.
# BOINC_CPPFLAGS should point at directories containing boinc_api.h and its
# companion headers (usually .../include/boinc, or BOINC's api and lib trees).
HAVE_BOINC     ?= 0
BOINC_CPPFLAGS ?=
BOINC_LIBS     ?= -lboinc_api -lboinc -lpthread
# Distribution binaries carry their C++ and GCC support runtimes. These flags
# apply only to the BOINC link; set BOINC_HOST_STATIC= to opt out explicitly.
BOINC_HOST_STATIC ?= -static-libstdc++ -static-libgcc
ifeq ($(HAVE_BOINC),1)
BOINC_DEFS := -DHAVE_BOINC
BENCH_LIBS := $(BOINC_LIBS)
BENCH_LINKFLAGS := $(foreach flag,$(BOINC_HOST_STATIC),-Xcompiler=$(flag))
# A BOINC application binary is distributed to CPUs other than the build host.
# Do not bake the build machine's ISA into the host-only C/C++ objects.
HOST_TUNE ?=
else
BOINC_DEFS :=
BENCH_LIBS :=
BENCH_LINKFLAGS :=
HOST_TUNE ?= -march=native
endif

# The CUDA runtime is linked statically in EVERY build, not only BOINC ones. A
# distributed binary cannot rely on a matching libcudart on the volunteer's
# host, and a local build that links it dynamically fails to start wherever the
# toolkit's lib directory is not on the loader path -- a plain `make && ./bench`
# on a stock CUDA install. It costs ~1 MB against a binary the fat gencode
# already dominates. Pass CUDART_LINK=shared to opt out.
CUDART_LINK ?= static

# -MMD -MP: generate header dependencies. Without them the pattern rules below
# listed only bench.h and plattice.cuh, so editing bigint.cuh, prp.cuh or
# td.cuh left a stale bench_kernels.o and the binary silently did not contain
# the change under test.
# -t 0: run the per-target ptxas passes concurrently, one thread per CPU. The
# gencode list above is otherwise walked serially, which is where the bulk of a
# fat build goes; see the timing table. Harmless when GPU_ARCH picks one target.
NVCC_FLAGS = $(NVCC_ARCH) -t 0 -O3 -std=c++17 -lineinfo -MMD -MP \
             -Xcompiler "-O3 -Wall" $(DEFS) $(CF_LMAX_DEF) $(BOINC_DEFS) $(BOINC_CPPFLAGS)
CFLAGS     = -O3 $(HOST_TUNE) -Wall -Wextra -std=c11 -MMD -MP \
             $(DEFS) $(CF_LMAX_DEF) $(BOINC_DEFS)
CXXFLAGS   = -O3 $(HOST_TUNE) -Wall -Wextra -std=c++17 -MMD -MP \
             $(DEFS) $(CF_LMAX_DEF) $(BOINC_DEFS) $(BOINC_CPPFLAGS)

CU_SRCS  = bench_main.cu bench_kernels.cu
C_SRCS   = fb_load.c verify_cpu.c poly.c primes.c rfb.c fb_cado.c platform.c tuned.c sym.c
CPP_SRCS = boinc_support.cpp

CU_OBJS  = $(CU_SRCS:.cu=.o)
C_OBJS   = $(C_SRCS:.c=.o)
CPP_OBJS = $(CPP_SRCS:.cpp=.o)
# runlog.o is deliberately NOT in C_SRCS: fbtest links C_OBJS, and it is a
# CPU-only gate that must keep building on a machine with no driver library.
# watchdog.o is out for the same reason once removed -- it is the only object
# that needs a thread, and the CPU-only gates must not grow a pthread link.
OBJS     = $(CU_OBJS) $(C_OBJS) $(CPP_OBJS) runlog.o watchdog.o autoparam.o fbgen_lib.o fbgen_gpu_lib.o
TEST_OBJS = slabtest.o

# Switching HAVE_BOINC on an existing tree must rebuild boinc_support.o; make
# otherwise sees the same source timestamp and quietly reuses the no-op object.
# Include the BOINC include/link settings and host tuning in the signature so a
# changed deployment build cannot reuse objects produced for another one.
BOINC_STAMP := .boinc.stamp
BOINC_SIGNATURE := HAVE_BOINC=$(HAVE_BOINC)|BOINC_CPPFLAGS=$(BOINC_CPPFLAGS)|BOINC_LIBS=$(BOINC_LIBS)|BOINC_HOST_STATIC=$(BOINC_HOST_STATIC)|HOST_TUNE=$(HOST_TUNE)
$(shell [ "$$(cat $(BOINC_STAMP) 2>/dev/null)" = '$(BOINC_SIGNATURE)' ] || printf '%s' '$(BOINC_SIGNATURE)' > $(BOINC_STAMP))

# The commit the binary was built from, stamped into the run log's header so a
# log can be traced back to a source tree (STATUS.md item 12b). --dirty matters
# more than the hash: an uncommitted tree is exactly the case where the hash
# alone would be a lie. Stamped like the two above so that moving HEAD rebuilds
# it -- and ONLY runlog.o depends on it, which is why the string lives in that
# 200-line object and not in bench_main.cu: a commit must not cost a recompile
# of a CUDA translation unit. Unlike the nvidia-smi probe further up, `git
# describe` is local, cheap, and safe to run while a job is sieving.
#
# --dirty alone is not enough: git considers a tree with only UNTRACKED files
# clean, so a build from commit X plus a new uncommitted source stamps a bare
# X and the log's central claim becomes false in exactly the case the flag was
# added for. The porcelain check covers that; it lists untracked files but not
# ignored ones, so build products do not trip it.
#
# Kept as three plain assignments: a `case` inside $(shell ...) ends the make
# function at its first `*)`, and `wc -l` rather than the file list keeps a
# filename containing `$` or a paren out of a macro definition.
#
# The -f test is load-bearing and is NOT redundant with the content compare.
# DEFS is empty in every default build, and `cat` on a missing file also yields
# empty, so a content-only check reports "unchanged" and never creates the
# stamp -- while $(OBJS) still depends on it, leaving every fresh clone and
# every `make clean && make` dead at "No rule to make target '.defs.stamp'".
# The four sibling stamps never hit this because none of their values can be
# empty. Test existence first, then content.
DEFS_STAMP := .defs.stamp
$(shell { [ -f $(DEFS_STAMP) ] && [ "$$(cat $(DEFS_STAMP))" = '$(DEFS)' ]; } || \
        printf '%s' '$(DEFS)' > $(DEFS_STAMP))
# Every object AND the two tools that compile straight from .c to a binary
# without going through $(OBJS). Those two escaped the stamp, so
# `make DEFS=... dumpcmp` reported "up to date" and linked a binary built
# without the define -- the exact hole the stamp exists to close.
$(OBJS) $(TEST_OBJS): $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)

GIT_STAMP := .git.stamp
GIT_RAW  := $(shell git -C . describe --always --abbrev=8 2>/dev/null)
GIT_DIRT := $(shell git -C . status --porcelain 2>/dev/null | wc -l)
GIT_DESC := $(if $(GIT_RAW),$(GIT_RAW)$(if $(filter-out 0,$(GIT_DIRT)),-dirty),unknown)
$(shell [ "$$(cat $(GIT_STAMP) 2>/dev/null)" = '$(GIT_DESC)' ] || printf '%s' '$(GIT_DESC)' > $(GIT_STAMP))

runlog.o: CFLAGS += -DBENCH_GIT_DESC='"$(GIT_DESC)"' -DBENCH_DEFS='"$(DEFS)"'
runlog.o: $(GIT_STAMP)

# CUDART_LINK changes the link line and nothing else, so it gets its own stamp.
# Folding it into BOINC_SIGNATURE would make every object depend on it, and
# `make CUDART_LINK=shared` would recompile the whole fat CUDA build (214-309 s
# by the table above) to change one linker argument.
LINK_STAMP := .link.stamp
LINK_SIGNATURE := CUDART_LINK=$(CUDART_LINK)
$(shell [ "$$(cat $(LINK_STAMP) 2>/dev/null)" = '$(LINK_SIGNATURE)' ] || printf '%s' '$(LINK_SIGNATURE)' > $(LINK_STAMP))

# fbgen_gpu IS in `all`, and normscan with it. Both were left out on the
# reasoning that bench already compiles fbgen_gpu.cu as fbgen_gpu_lib.o, so
# building the standalone tool compiles that translation unit twice -- true, but
# it reasons about SERIAL cost, and the second compile is not on the critical
# path. Measured 2026-08-27, clean tree, -j8:
#
#     make -j8 all              667.1 s
#     make -j8 all fbgen_gpu    648.6 s     <- marginal cost -18.5 s, i.e. noise
#
# fbgen_gpu.o is ~105 s and disappears inside bench_kernels.o's ~750 s ptxas
# window. Leaving it out bought nothing and cost every fresh clone the slower
# factor-base path (10.6 s vs 3.4 s at alim 200M, 16 threads vs the GPU), plus a
# testsieve message telling the operator to run `make GPU_ARCH=native
# fbgen_gpu`, which on a default fat tree rewrites .arch.stamp and invalidates
# every CUDA object -- the exact hazard that message exists to avoid.
all: bench fbtest fbgen fbgen_gpu sqgentest normscan dumpcmp mkcofbatch

# -ldl for runlog.o, which dlopen()s libnvidia-ml at run time rather than
# linking it: the heartbeat's GPU columns must not become a build dependency,
# and a host with a driver but no toolkit still has the versioned soname. On
# glibc 2.34 and later dlopen is in libc and this resolves to an empty stub.
# -lpthread for watchdog.o. On glibc 2.34+ the symbols are in libc and this
# resolves to an empty stub, exactly as -ldl does above; it is spelled out so
# the link keeps working on an older host and on a build without BOINC, whose
# BOINC_LIBS supplies it by accident today.
bench: $(OBJS) $(ARCH_STAMP) $(BOINC_STAMP) $(LINK_STAMP)
	$(NVCC) $(NVCC_ARCH) --cudart $(CUDART_LINK) -Xlinker --gc-sections \
		$(BENCH_LINKFLAGS) -o $@ $(OBJS) $(BENCH_LIBS) -lm -ldl -lpthread

# Only the CUDA objects care about the arch; the C objects are host-only.
$(CU_OBJS): $(ARCH_STAMP)
# HAVE_BOINC changes boinc_support.cpp and may change host-code portability.
$(OBJS): $(BOINC_STAMP)

# CPU-only correctness gates. No CUDA, so these run on a busy box and on
# machines without the card.
fbtest: fbtest.c $(C_OBJS)
	$(CC) $(CFLAGS) -o $@ fbtest.c $(C_OBJS) -ldl -lm

# Native algebraic factor-base generator; deliberately CPU-only and free of
# CADO/GMP dependencies. It shares the job/poly parser and prime enumerator.
fbgen: fbgen.c poly.o primes.o sym.o
	$(CC) $(CFLAGS) -o $@ fbgen.c poly.o primes.o sym.o -lm -pthread

# Standalone GPU factor-base generator and benchmark.  It can either price the
# ordinary-root kernels or write a reusable native roots file with --out.
# In `all` since 2026-08-27; see the note there for why compiling this
# translation unit twice turned out to be free.
fbgen_gpu: fbgen_gpu.o fbgen_lib.o fb_load.o fb_cado.o poly.o primes.o platform.o sym.o $(ARCH_STAMP) $(LINK_STAMP)
	$(NVCC) $(NVCC_ARCH) --cudart $(CUDART_LINK) -o $@ \
		fbgen_gpu.o fbgen_lib.o fb_load.o fb_cado.o poly.o primes.o platform.o sym.o -lm

fbgen_gpu.o: $(ARCH_STAMP) $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)

# Same CUDA root generator, linked into production bench without the standalone
# benchmark main().  The generated algebraic FB is now the pipeline default
# when no --fb1/--cadofb file is supplied.
fbgen_gpu_lib.o: fbgen_gpu.cu bench.h $(ARCH_STAMP) $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(NVCC) $(NVCC_FLAGS) -DFBGEN_GPU_LIBRARY -c $< -o $@

# The same exact root finder drives on-the-fly special-q generation in bench.
# Keep it in one source: a copied degree-5 root finder would eventually drift
# from the factor-base generator whose output is gated against CADO. Function
# sections let the final links discard fbgen's CLI/thread-pool half, so sharing
# the implementation does not give bench or sqgentest a pthread dependency.
fbgen_lib.o: fbgen.c bench.h
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -DFBGEN_LIBRARY -c $< -o $@

symcheck: symcheck.c poly.o sym.o fbgen_lib.o primes.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ symcheck.c poly.o sym.o fbgen_lib.o primes.o -ldl -lm

symcheck-gate: symcheck
	sh ./symcheck.sh

sqgentest: sqgentest.c fbgen_lib.o poly.o primes.o sym.o
	$(CC) $(CFLAGS) -Wl,--gc-sections -o $@ $^ -ldl -lm

# Planning-time norm-width survey. Same objects the siever uses -- sqgen for
# (q,rho), qlat_build/norm_setup for the bound -- so it cannot drift from what
# pipe_side_prepare_q will actually enforce. CPU only, no CUDA.
normscan: normscan.c fbgen_lib.o poly.o primes.o sym.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -Wl,--gc-sections -o $@ normscan.c fbgen_lib.o poly.o primes.o sym.o -ldl -lm

dumpcmp: dumpcmp.c $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ $< -lm

# CPU-only checkpoint-format gate. In particular, BOINC output paths may
# contain whitespace after filename resolution, so candidate identity must not
# depend on the checkpoint parser's ordinary whitespace tokenisation.
ckpttest: ckpttest.c ckpt.h bench.h platform.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ ckpttest.c platform.o -ldl -lm

stoptest: stoptest.c platform.h platform.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ stoptest.c platform.o -ldl -lm

runlogtest: runlogtest.c runlog.h runlog.o platform.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ runlogtest.c runlog.o platform.o -ldl -lm

# Saved tuning's rules (tuned.c): the file format, the allowlist, the key, each
# family's explicit-flag rule and the declines. CPU-only, like stoptest.
tunedtest: tunedtest.c tuned.h tuned.o
	$(CC) $(CFLAGS) -o $@ tunedtest.c tuned.o

# Automatic parameter selection (autoparam.c): Dickman rho, exact alpha and
# Murphy-E, SNFS/GNFS detection, window integration, normscan, and sidecar/job
# writers. CPU-only, no card.
autoparamtest: autoparamtest.c autoparam.h autoparam.o fbgen_lib.o poly.o primes.o platform.o sym.o $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -Wl,--gc-sections -o $@ autoparamtest.c autoparam.o fbgen_lib.o poly.o primes.o platform.o sym.o -ldl -lm

# joins the two per-side --emit-cof files into cofactorisation batch input
mkcofbatch: mkcofbatch.c $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(CC) $(CFLAGS) -o $@ $< -lm

%.o: %.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

-include $(OBJS:.o=.d) $(TEST_OBJS:.o=.d) fbgen_gpu.d

clean:
	rm -f bench fbtest fbgen fbgen_gpu sqgentest symcheck normscan dumpcmp mkcofbatch ckpttest stoptest runlogtest tunedtest autoparamtest slabtest fillruletest multest xftest *.o *.d $(ARCH_STAMP) $(BOINC_STAMP) $(LINK_STAMP) $(GIT_STAMP) $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)

.PHONY: all clean check ckptcheck stopcheck runlogcheck tunedcheck tunecheck autoparamcheck mulcheck xfcheck cofcheck chunkcheck chunksimcheck fbgencheck fbgpucheck sqgencheck walkcheck slabcheck fillrulecheck skipcheck degradecheck jobcheck schedcheck symcheck-gate

# `check` depended on fbtest alone, so the whole CUDA path -- kernels, the
# cofactoriser, the pipeline -- could fail to compile while the gates reported
# "all gates passed". Depend on `all`.
check: all ckptcheck stopcheck runlogcheck tunedcheck tunecheck symcheck-gate autoparamcheck mulcheck xfcheck cofcheck chunksimcheck fbgencheck sqgencheck walkcheck slabcheck fillrulecheck jobcheck
	./fbtest --fb1 ../oracle/c183.fb1

# The cofactor products' gate (finding 153): cofac_arith.cuh's PTX mz_mul<3>
# and mz_mul<4> -- the code k_cofac runs -- against a bit-serial reference, on
# every size up to the widths' limits, near those limits and on structured
# words, where random moduli miss the top word's carries. Needs a card, like
# cofcheck. Rerun work/eomul/mutants.py against it after changing the chains.
multest: multest.cu cofac_arith.cuh bench.h $(ARCH_STAMP) $(DEFS_STAMP) $(CF_LMAX_STAMP) $(BN_LIMBS_STAMP) $(PIPE_K_STAMP)
	$(NVCC) $(NVCC_FLAGS) -o $@ multest.cu

mulcheck: multest
	./multest

# The transform fast path's device half (finding 155): pl_transform_fast_try
# and its device-only primitives (PL_MULHI32, PL_CLZ32) as compiled for the
# card, against the host's. A device-only fault there is silent in a run -- the
# self-check fails, every entry falls through, relations stay identical -- and
# no CPU gate compiles the device spelling. Needs a card, like mulcheck. Rerun
# work/twin/xfmutants.py against it after changing those primitives.
xftest: xftest.cu plattice.cuh td.cuh bench.h $(ARCH_STAMP) $(DEFS_STAMP)
	$(NVCC) $(NVCC_FLAGS) -o $@ xftest.cu

xfcheck: xftest
	./xftest

ckptcheck: ckpttest
	./ckpttest

# The clean-stop hook. A CPU gate, like ckptcheck: it needs no card and no
# oracle input, and it guards a path -- signal disposition around the band --
# whose regression is silent until an operator asks a real run to stop.
stopcheck: stoptest
	./stoptest

runlogcheck: runlogtest
	./runlogtest

# Saved tuning (tuned.h). A CPU gate: no card.
tunedcheck: tunedtest
	./tunedtest

# Automatic parameter selection (autoparam.h). CPU-only gate: no card.
autoparamcheck: autoparamtest
	./autoparamtest

# tune.sh's saving rules against a fake bench (tunecheck.sh). No card.
tunecheck:
	sh ./tunecheck.sh

# The lattice-walk gate, which nothing used to run. `--verify` is refused under
# --pipeline (harness_only), and cofcheck/testsieve/every band run use
# --pipeline -- so the walk cases were "permanent" in the source and dead in
# practice. A regression in pl_make/pl_next at an untested aspect ratio would
# have shipped.
#
# `--verify-only`, NOT `--verify`. The latter deliberately falls through to
# run_bench() -- that fall-through is finding 32's apply-parity gate -- which
# drags in a CUDA device and the 60 MB untracked ../oracle/input.job.afb.0.
# This target is a CPU gate inside `check`, and a CPU gate that needs a card
# and an untracked oracle file is not one: it would fail on a driverless box,
# on a box whose card is busy, and on any fresh clone. --verify-only runs the
# walk cases and exits, touching no input at all.
walkcheck: bench
	@out=$$(./bench --verify-only 2>&1); st=$$?; \
	 printf '%s\n' "$$out" \
	   | grep -E 'Franke-Kleinjung|primes x 5 roots|row-tier|FAILED' \
	   | sed 's/^/  /'; \
	 if [ $$st -ne 0 ]; then \
	   printf '%s\n' "$$out" | tail -20 | sed 's/^/  | /'; \
	   echo "  walkcheck FAILED (exit $$st)"; exit 1; \
	 fi


slabtest: slabtest.o $(C_OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ -ldl -lm

# CPU-only arithmetic/scheduling gate for j-slabbing.  It covers automatic and
# forced plans, partial tails, actual bkthresh -> small-FB -> pmax wiring,
# congruence phase translation, and the exact w<2^31 range used by the existing
# reciprocal in the hot direct-TD loop.
slabcheck: slabtest
	./slabtest

# The L2 fill rules (fillrules.cuh), on the host. In `check` and not behind a
# card on purpose: at the DEFAULT region target both --fill-gate-coarse and
# --fill-passes switch themselves off from 16 MB of L2 up, so on the 48 MB card
# this tree is developed on the ordinary local run never exercises the auto
# path. Note the qualifier -- the trigger is the gate's size against L2, NOT
# L2 alone, so a larger jmax does reach it even here: at logI 16 with
# jmax 32768 (--region 16) the shift-3 gate is 32 MB against an L2/2 of 24 MB
# and the rule sets coarse = 2. Group 2 below checks both, so the exemption
# this comment claims is measured rather than asserted. The rule is pure host
# arithmetic
# and is checked here against the numbers PR #13's own commit message states
# for its 4 MB-L2 RTX 3070, plus the 2 MB 3060 we measured on. fillcheck.sh
# proves the kernels are output-identical with the flags forced; this proves
# the rule that decides when to set them.
fillruletest: fillrulecheck.c fillrules.cuh
	$(CC) -I. -O1 -Wall -Wextra -o $@ fillrulecheck.c

fillrulecheck: fillruletest
	./fillruletest

fbgencheck: fbgen
	./fbgencheck.sh

# Explicit GPU gate: not part of `check`, because the ordinary CPU suite must
# remain runnable on build hosts with no NVIDIA device.
fbgpucheck: fbgen fbgen_gpu
	./fbgpucheck.sh

# The PIPE_Q_SKIP gate: a special-q too wide for this build's exact-norm type is
# passed over and the band continues. Needs a CARD, so it is deliberately NOT in
# `check` -- same reason fbgpucheck is not.
#
# Needs `normscan` as well as `bench`: the jobs are generated to overflow THIS
# build's width, and normscan is the oracle that says the construction landed.
#
# RUN IT AT `make BN_LIMBS=4`. Above 128 bits it skips itself with an
# explanation rather than failing: a job that overflows a wider type has norms
# too large to yield survivors at bounds a gate can afford, and a survivor-less
# special-q is fatal by design (pipeline.cuh:2018). The path it covers is
# width-independent, so one width is enough.
skipcheck: bench normscan
	./skipcheck.sh

# GPU gate for the degradation ceiling (PIPE_LOST_MAX / PIPE_SLAB_SKIP_MAX and
# the exit-5 stop). RUN IT AT `make PIPE_K=8`: the ceiling's only naturally
# drivable trigger is a large-prime list too small for a well-formed job, and
# the default 16 never truncates one. Against any other build it says so and
# exits 0 rather than passing green on a build that cannot fire it.
#
# 8 rather than a smaller value because it makes the band MIXED -- ~6% of q
# lost, the rest sieved -- which is what lets the gate check that earned
# relations survive the stop, that they still reconstruct, and that the run
# log records the band as degraded. All three are guarded on work having been
# done, so a PIPE_K that loses every q cannot reach them. Takes ~8 min.
#
# Not in `check` for the same two reasons skipcheck is not: it needs a card, and
# it needs a deliberately misconfigured build.
degradecheck: bench
	./degradecheck.sh

sqgencheck: sqgentest
	./sqgentest

# A GPU golden test over the cofactoriser: rho and ECM on the parity special-q,
# the even-cofactor invariant, the bounds refusals, and a candidate file with no
# trailing newline. Each case asserts an exact relation count, so a silent
# change of method or a truncated parse fails here rather than in a band run.
cofcheck: bench
	@./cofcheck.sh

# Row 76's rank-scan-ahead bound (finding 194): scheduling-only, so the gate is
# identity (relations byte for byte) plus a per-arm engagement witness, with the
# old bound restored through PIPE_TEST_RK_NB_MAX so both arms run on one binary.
# It also checks that k_apply_ovf_dense's dense fallback ran for real and agreed
# between the arms -- the resident-wave grid that round also tried was REVERTED
# (finding 194 measured it at +3.75% on snfs301), so there is no grid arm.
# NEEDS A CARD and runs real jobs from oracle/ and work/, so it is NOT in
# `check`.
#
# NOTE this target depends on `bench`, so it rebuilds and then tests the in-tree
# bench/bench -- the binary a BOINC client execs, and nvcc is not reproducible.
# To gate a candidate build without touching that binary, skip make and run
# `BENCH=../path/to/bench sh schedcheck.sh` from bench/ instead.
schedcheck: bench
	@./schedcheck.sh

# job_to_msieve.sh, which writes the polynomial msieve post-processes with.
# No binary and no card: it is in `check` because its failure mode is SILENT
# (a wrong A line still parses, and the relations still verify against the
# SIEVER's polynomial, so nothing shows until the linear algebra returns only
# trivial dependencies) and because nothing covered that file until a
# present-but-empty coefficient was found becoming "A2 0" on 2026-12-22.
jobcheck:
	@cd .. && sh jobcheck.sh

# The AUTO chunk controller. NOT in `check`: it needs its own build (the valve
# bound has to be lowered before any healthy card can reach it) and a band of
# a few hundred special-q, so it is run deliberately rather than with the rest.
#
#   make chunkcheck
#
# and the control, which must FAIL:
#
#   make DEFS=-DCOF_CHUNK_NO_CEILING bench && make chunkcheck
#
# It runs the SHIPPING binary at the SHIPPED bound. Do not lower the bound with
# DEFS to make the valve fire more readily -- at a bound the device cannot
# reach, the valve fires every flush, suppresses the steering, and the gate
# stops testing the thing it exists for. See the script's header.
chunkcheck: bench
	@./chunkcheck.sh ./bench ../oracle/c183.poly $(CHUNKCHECK_NQ) $(CHUNKCHECK_CURVES)

# The startup slab calibration (slabcal.cuh): what must hold on every card --
# it reports once, the band runs what it reported, its probes print nothing on
# stdout, --no-slab-calib and --slab-j turn it off, and the plan never changes
# a relation. Needs a card and ../oracle/c183.fb1. NOT in `check`, like
# chunkcheck: the plan it picks is the card's, and it costs a few minutes of
# GPU. The plan is deliberately never asserted -- which plan is right is the
# question calibration exists to answer, and it differs per card.
calibcheck: bench
	@./calibcheck.sh

# The same controller with NO GPU AT ALL. gen_chunksim.py lifts it verbatim out
# of cofq_flush and compiles it for the host, so it cannot drift from the code
# it reports on, and it drives every device response on purpose instead of
# whichever one a particular card happens to produce. Seconds, not minutes, and
# it needs no nvcc -- which is the point: chunkcheck above needs an NVIDIA card,
# and the branches that matter never fire on healthy hardware.
.PHONY: chunksimcheck calibcheck
chunksimcheck:
	@./chunksimcheck.sh
