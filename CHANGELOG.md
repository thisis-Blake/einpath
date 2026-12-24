# Changelog

All notable changes to `einpath` are listed here. Version numbers follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - Unreleased

### Added

- **Larger engine limits.** The C99 engine now accepts up to 16,384 tensors and 32,768 indices (v0.1.0: 2,048 of each). Bitsets are heap-allocated with a per-graph word width (`ceil(n / 64)` 64-bit words per mask), so memory follows the actual network. Every allocation is checked. I verified the engine end to end on networks with 8,281, 12,000 and 16,384 tensors: exact big-integer FLOPs, `cotengra.ContractionTree`, and the tree-decomposition axioms all agree.
- **Two opt-in scoring rules**, `variant="unified"` (an evolved 11-line nonlinear rule) and `variant="linear30"` (a 30-weight CMA-ES linear rule that accepts custom `weights`). Both use six new exact primal-graph features (indices 24 to 29): `fill_log`, `fill_frac`, `simplicial_merge`, `min_elim_clique`, `nbr_size_delta` and `ctx_uniform_hyper`. With `cotengra` `k=8` on PACE 2017 they reach 6.249 and 6.279 mean log10 FLOPs, against 6.446 for `MinFill` + `k=8` (p = 0.015 and p = 0.028). On `#SAT` they tie it (6.796 and 6.791 vs 6.828). The rules were fitted on synthetic training graphs only, never on a benchmark suite.
- **Greedy guard.** Above 2,048 tensors or indices, and when `opt_einsum` is installed, `Optimizer` also computes `opt_einsum`'s greedy path and keeps whichever needs fewer exact FLOPs. The new field `SearchStats.greedy_guard` is `True` when the greedy path won. On large regular 2D and 3D lattices the default rule is weaker than greedy, so this keeps large networks at least as good as under v0.1.0.
- **Input validation.** Malformed graphs (an index out of range, a negative index, non-monotone offsets, a NaN or invalid dimension) are rejected with the `malformed_graph_input` error instead of being silently truncated.
- **ABI check.** The loader ignores a stale pre-0.2 engine build in the package or cache directory and compiles a fresh one.

### Changed

- **The default rule is faster, with identical output.** The 1-hop lookahead now skips empty 64-bit words and uses an exact integer shortcut when every dimension is 2. That makes `compact` `1shot` take 0.85× its v0.1.0 time on Sycamore-53, 0.94× on Fresh-50, 1.00× on PACE 2017 and 0.99× on `#SAT`. No suite got slower. The word-skipping paths only switch on when bitset rows span 4 to 64 words, so narrow graphs keep the v0.1.0 loop. The new rules also get a faster fill-in count and cached clique weights.
- **Networks beyond the limits** still fall back to greedy with a `RuntimeWarning`, and the warning now states the reason. If the engine runs out of memory, `Optimizer` now falls back the same way instead of raising.
- **Plain strict build.** `einpath_engine.c` now compiles with `gcc -O3 -std=c99 -ffp-contract=off -Wall -Wextra -Werror` (and `-pedantic`) with 0 warnings and no extra `-D` flags. Passing `-D_POSIX_C_SOURCE=200809L` (as `setup.py` does) or leaving it out gives a byte-identical library.
- **Weights validation.** Custom `weights` must be finite, with 24 entries for `"linear"` and 30 for `"linear30"`.

### Fixed

- Two latent bugs in the pure-Python fallback: the order of pair de-duplication, and `pow` vs `exp2` in the log-sum helper. Neither changed any v0.1.0 result (258 of 258 comparisons identical).

### Compatibility

- **Bit-exact with v0.1.0** on 126 standard graphs (Sycamore-53, PACE 2017, `#SAT`, Fresh-50 and my earlier 20-network held-out suite) in 8 configurations: 1,008 of 1,008 comparisons match on every SSA path and every output field, with a maximum FLOP difference of 0.
- **C vs Python.** The pure-Python fallback matches the C engine bit for bit on Python 3.11 and newer. Python 3.10 has no `math.exp2`, so the fallback uses `2.0 ** x` there, which can differ in the last bit on about 0.1% of inputs and flip a rare near-tie.
- **When not to use the new rules.** Keep `compact` for circuits you plan to slice: at a `2^28` memory target on Sycamore-53, `SliceFinder` gives 20.279 (`unified`) and 20.835 (`linear30`) mean log10 FLOPs against 19.465 for `compact`. The new rules' `1shot` also takes about 1.2–2.3× the `compact` time at standard sizes, and can take minutes on networks with thousands of tensors.

## [0.1.0] - 2026-12-23

- First public release: C99 bitset engine with a pure-Python fallback, the `compact`, `primary` and `linear` rules, `1shot` / `raw_1shot` / `fast` / `balanced` modes, local exact DP polish, the `opt_einsum` drop-in `Optimizer`, `find_path`, and the `cotengra` bridge.
