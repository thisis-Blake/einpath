# einpath

`einpath` is a fast C99 and pure-Python `einsum` tensor contraction path optimizer. I built it as a zero-dependency drop-in optimizer for `opt_einsum` (and NumPy, PyTorch, and JAX via `opt_einsum` or `einsum_path`), a standalone path finder, and a fast millisecond initializer for `cotengra`'s subtree reconfiguration and slicing.

The contraction order changes only the FLOPs and intermediate memory required to evaluate an einsum expression. In exact arithmetic every contraction path gives the same result; in floating point, different orders round differently, so results can differ in the last bits.

## What's new in 0.2.0

- **Much larger networks.** The C99 engine now handles up to 16,384 tensors and 32,768 indices, up from 2,048 of each in v0.1.0. Bitsets are allocated per graph, so memory follows the actual network instead of a fixed maximum. Malformed input (an out-of-range or negative index, broken offsets, a NaN or invalid dimension) is now rejected instead of being silently truncated.
- **Planning large networks now takes seconds.** Above 2,048 tensors or indices v0.1.0 returned a greedy path straight away; v0.2 runs the C engine there. On my test machine that takes 1.35 s against 0.14 s for greedy on a 6,000-tensor hypergraph, and 3.25 s against 0.78 s on a 16×16×16 lattice. At the limits it takes longer: about 7 s for a 16,384-tensor tree with loops and about 20 s for a 128×128 periodic lattice (16,384 tensors and exactly 32,768 indices), with peak memory under 400 MB.
- **Greedy guard for large networks.** Above 2,048 tensors or indices einpath also computes the plain greedy path and keeps whichever needs fewer exact FLOPs. `SearchStats.greedy_guard` tells you when greedy won. Below 2,048 nothing changes.
- **Work guard and fallbacks.** Before it allocates anything large, the engine estimates the work of the search. A hyperedge shared by thousands of tensors, a tensor that touches thousands of others, or thousands of disconnected pieces are rejected in milliseconds, and so are networks beyond the limits. These cases, and an engine allocation failure, get the greedy path with a `RuntimeWarning`. The greedy path comes from einpath's own copy of `opt_einsum`'s greedy, which returns the same path, so `Optimizer`, `find_path` and the `cotengra` bridge behave the same with or without `opt_einsum` installed.
- **The same paths as v0.1.0, a bit faster.** On the standard benchmark graphs every path and every reported number matches v0.1.0 bit for bit: 1,008 of 1,008 engine comparisons over 126 graphs and 8 configurations, and 1,260 of 1,260 `Optimizer` results (SSA and linear paths, 10 configurations, C and Python backends). The default `compact` rule got faster: its `1shot` time is 0.85× v0.1.0's on Sycamore-53 and 0.94× on Fresh-50, and no suite got slower.
- **One opt-in, experimental rule for graph-like workloads.** `variant="linear30"` adds six exact MinFill / min-degree features to the 24 of the linear rule. With `cotengra` `k=8` it reaches a mean of 6.279 log10 FLOPs on PACE 2017 against 6.446 for `MinFill` + `k=8`, better on 19 of 26 graphs (paired bootstrap p = 0.028 uncorrected, about 0.11 after a Bonferroni correction for the four headline comparisons I ran). On `#SAT` there is no statistically significant difference (6.791 vs 6.828, p = 0.48). I picked `linear30` after seeing these results, so treat the gain as provisional.
- **`compact` stays the default; read this before using `linear30`.** On sliced circuits it is much worse: at a `2^28` memory target on Sycamore-53 the sliced contraction costs about 23× more FLOPs than with `compact` using `SliceFinder`, and about 98× more with `slice_and_reconfigure`. On large regular lattices it can be very slow: one pass on the 4,096-tensor 16×16×16 lattice took 179 s against 1.8 s for `compact`. Use `compact` for sliced circuits and for large or regular lattices. At standard sizes its `1shot` takes 1.25× (Fresh-50) to 2.29× (Sycamore-53) the `compact` time on average, timed on one pinned core (PACE 2017 1.70×, `#SAT` 1.99×; single graphs 0.93× to 3.2×).

The full list is in [CHANGELOG.md](CHANGELOG.md).

## Quick start

Drop-in `opt_einsum` usage:

```python
import opt_einsum as oe
import einpath

out = oe.contract("ab,bc,cd->ad", x, y, z, optimize=einpath.Optimizer())
```

Standalone path finding (works with zero external packages installed):

```python
import einpath

inputs = [("a", "b"), ("b", "c"), ("c", "d")]
output = ("a", "d")
sizes = {"a": 16, "b": 64, "c": 32, "d": 16}

path = einpath.find_path(inputs, output, sizes)
# Compatible directly with NumPy: np.einsum("ab,bc,cd->ad", x, y, z, optimize=["einsum_path", *path])
```

Two-line `cotengra` bridge (initialize fast in C99, then run `cotengra`'s `k=8` subtree reconfiguration):

```python
import einpath

tree = einpath.cotengra_reconfigure(inputs, output, sizes, subtree_size=8)
```

## Installation

```bash
pip install "git+https://github.com/thisis-Blake/einpath.git@v0.2.0"
# Optional integrations:
pip install "einpath[opt-einsum] @ git+https://github.com/thisis-Blake/einpath.git@v0.2.0"
pip install "einpath[cotengra] @ git+https://github.com/thisis-Blake/einpath.git@v0.2.0"
```

`einpath` has **zero runtime dependencies**. When installed with a C compiler present, it builds its C99 shared library (`einpath_engine.c`) automatically (or compiles once into your user cache directory on first import); if no C compiler is present, it falls back transparently to a pure-Python engine (`backend="python"`). On the Python versions I tested (3.12 and 3.14) the pure-Python engine matched the C engine bit for bit on every test graph; it relies on `math.exp2`, which Python 3.11 added. Python 3.10 lacks `math.exp2`, so there the fallback can differ in the last bit on about 0.1% of inputs, which can flip a rare near-tie between two pairs.

## Modes and API

| Mode | Behavior | Typical latency (20–120 tensors) |
|---|---|---:|
| `"1shot"` *(default)* | Deterministic 1-pass scoring + fast `k=5` local subtree cleanup (exact `k=7` DP for `<= 7` tensors) | ~1.0 ms |
| `"raw_1shot"` | Pure deterministic 1-pass scoring with zero DP cleanup | ~0.9 ms |
| `"fast"` | 50 ms multi-start search + `k=7` DP polish on top-4 diverse trees | ~45 ms |
| `"balanced"` | 250 ms multi-start search + `k=7` DP polish on top-4 diverse trees | ~190 ms |

Additional options on `einpath.Optimizer` and `einpath.find_path`:

- `time_budget_ms`: custom multi-start budget in milliseconds (e.g., `Optimizer(time_budget_ms=100)`).
- `variant`: `"compact"` (default, a 10-line nonlinear rule), `"primary"` (a richer nonlinear rule), or `"linear"` (a 24-feature linear rule for custom `weights` or ablations). Since v0.2 there is one opt-in, experimental rule, `"linear30"` (a 30-feature CMA-ES linear rule that also accepts custom `weights`), for graph-like `d=2` workloads such as PACE 2017 and `#SAT`. Keep `compact` when you will slice the result or when the network is a large or regular lattice: there `linear30` gives about 23× (`SliceFinder`) to 98× (`slice_and_reconfigure`) more FLOPs after slicing Sycamore-53, and took 179 s against 1.8 s for one pass on a 4,096-tensor 3D lattice.
- `polish_k`: override local exact DP subtree size (`0` to `7`).
- `backend`: `"auto"` (default), `"c"`, or `"python"`.
- `path_format` (on `find_path`): `"linear"` (default, `opt_einsum`/`numpy`/`cotengra` pop-index format) or `"ssa"` (static-single-assignment node IDs).

Path finding keeps no state between calls, so one `Optimizer` can be reused across expressions and threads. `last_search` is overwritten by every call, though: if you read `last_search`, use one `Optimizer` per thread.

### Large networks and fallbacks

- **Above 2,048 tensors or indices** the engine path is compared with the plain greedy path and the cheaper one (in exact FLOPs) is returned. Planning takes seconds there, not milliseconds: up to about 20 s at the limits.
- **Beyond 16,384 tensors or 32,768 indices**, for graphs the work guard rejects, and if the engine cannot allocate memory, einpath returns the greedy path with a `RuntimeWarning` that names the reason. `SearchStats.backend` is then `"fallback_greedy"`.
- **The greedy path** is einpath's built-in copy of `opt_einsum`'s default greedy (and, with `memory_limit` up to 512 tensors, of its memory-limited greedy), so the result is the same with or without `opt_einsum` installed. Above 512 tensors a memory-limited fallback trims the plain greedy path to the limit instead: the memory-limited greedy's cost grows with the cube of the network size, and `opt_einsum`'s own version fails with a recursion error above about 1,000 tensors. Like `opt_einsum`'s, the greedy search slows down sharply when one index is shared by thousands of tensors or one tensor has thousands of legs.
- **All entry points behave the same:** `Optimizer`, `Optimizer.search_ssa`, `find_path` in both path formats, and the `cotengra` bridge.

## How it works (and an honest ablation)

Each candidate tensor pair `(u, v)` is described by 24 structural and cost features: local output/FLOP/elimination exponents, hyperedge-exact 1-hop lookahead, neighbor overlap, isoperimetric cut-to-mass ratio, 2D lazy-random-walk spectral coordinates, double-BFS peripheral sweep coordinates, label-propagation communities, current peak-memory pressure, and contraction progress.

In C99, an incremental 2-hop affected-neighborhood cache stores static per-pair features and only recomputes pairs touching the newly merged tensor or its immediate neighborhood (yielding 5×–11× faster 1-shot rollouts on 200–505-tensor hypergraphs with 0.00e+00 numerical drift relative to full rescanning).

I found the default 10-line nonlinear scoring rule (`compact`) via symbolic evolutionary search over algebraic scoring expressions on a separate synthetic training set, and then froze it with zero re-tuning before running any of the benchmarks below.

To test how much of the gain comes from the 24-feature C99 architecture versus the nonlinear formula itself, I ran an 18,000-evaluation CMA-ES linear control on the **exact same 24 features** (`variant="linear"`):

| Benchmark (raw 1-shot, no DP) | `opt_einsum` greedy | CMA-ES 24-feat linear | `einpath` nonlinear (`compact`) | Share from 24-feat C99 arch | Nonlinear OOD lift | Peak RAM delta (NL vs linear) |
|---|---:|---:|---:|---:|---:|---:|
| Fresh-50 unseen suite (`n=50`) | 8.556 | 7.879 | **7.812** | 91.0% | 1.17× | -0.08 log2 |
| Sycamore-53 `m=10..20` (`n=6`) | 23.085 | 19.584 | **18.699** | 79.8% | **7.66×** | -0.67 log2 (`-4.00` after `k=8`) |
| `#SAT` / Model Counting (`n=24`) | 7.801 | 7.467 | **7.392** | 81.5% | 1.19× (`1.28×` at 50–250 ms, `p=0.0014`) | -0.21 log2 |
| PACE 2017 Treewidth (`n=26`) | 7.908 | **7.186** | 7.255 | ~100% | 0.85× (ties at 50–250 ms: `1.01×`) | +0.12 log2 |

Bottom line: **roughly 80%–90% of the raw gain over standard greedy comes from the fast 24-feature C99 wavefront/lookahead/peak-RAM architecture itself**. The 10-line nonlinear formula adds a genuine zero-shot out-of-distribution lift on quantum circuits (`7.66×` raw 1-shot, `5.61×` FLOPs and `16×` lower peak RAM after `k=8` on Sycamore-53), `#SAT` (`1.28×` multi-start), and peak-memory discipline (`-1.01` log2 peak, `2.0×` less RAM on my earlier 20-network held-out suite), while tying or slightly trailing the linear weights on uniform `d=2` graph treewidth.

For v0.2 I added six exact features that the classic elimination heuristics use: the MinFill fill-in count and its fraction, whether a merge is simplicial, the smallest weighted elimination clique (the min-degree quantity), a neighbour-size delta, and a hyperedge-context feature. The C engine keeps them up to date incrementally after every merge. I fitted a CMA-ES linear rule on all 30 features (`linear30`) with the same 18,000-evaluation budget, on new synthetic training graphs only. Twelve of those 24 training graphs were synthetic PACE- and `#SAT`-style encodings, so the training set resembles those two suites more than it resembles circuits. An evolved nonlinear rule on the same 30 features did no better in `1shot` on PACE (6.335 vs 6.323), `#SAT` (6.850 vs 6.839) or Sycamore-53 (16.00 vs 15.31), and was only slightly ahead on Fresh-50 (7.618 vs 7.650, not significant), so I ship only the linear rule. These are observational comparisons on fixed suites; they do not prove that the new features cause the gain.

## Benchmarks

Every number below was produced by the installed `einpath` package on a single CPU thread (`OMP_NUM_THREADS=1`), with 100% of contraction trees verified independently via Python big-integer arithmetic and `cotengra.ContractionTree` (plus 3-axiom tree-decomposition verification on PACE 2017 and `#SAT`). See [benchmarks/README.md](benchmarks/README.md) to reproduce every table.

### 1. Fresh-50 unseen suite (zero external downloads, seed `20261224`)

50 deterministic networks spanning 5 families (10 small random graphs with 24–36 tensors, 10 medium random regular graphs with 58–90 tensors, 10 2D/3D lattices & brickwall circuits, 10 heterogeneous ML/Tucker/Transformer networks with dims 8–512, and 10 sparse degree-3–5 hypergraphs):

| Method | Mean `log10(FLOPs)` | Mean `log2(peak)` | Mean time | vs baseline (geom. FLOP ratio, 95% CI) | W / T / L |
|---|---:|---:|---:|---|---|
| `einpath` `raw_1shot` | 7.812 | 18.65 | 0.9 ms | n/a | n/a |
| `einpath` `1shot` *(default, `k=5`)* | **7.625** | **18.30** | **1.0 ms** | **8.53×** vs `oe` greedy/auto `[5.20×, 14.20×]` | 46 / 3 / 1 |
| `einpath` `1shot` vs `ctg` greedy | 7.625 | 18.30 | 1.0 ms | **17.15×** vs `ctg` greedy `[8.49×, 39.34×]` | 47 / 2 / 1 |
| `einpath` `fast` (50 ms) | **7.466** | **18.28** | **45.2 ms** | **4.17×** vs `oe` RandomGreedy `[2.74×, 7.04×]` | 50 / 0 / 0 |
| `einpath` `fast` (50 ms) vs `ctg` 50 ms | 7.466 | 18.28 | 45.2 ms | **1.73×** vs `ctg` HyperOpt 50 ms `[1.35×, 2.30×]` | 35 / 3 / 12 |
| `einpath` `balanced` (250 ms) | **7.462** | **18.23** | **191.2 ms** | 1.05× vs `ctg` HyperOpt 250 ms `[0.97×, 1.15×]` | 26 / 4 / 20 |
| `opt_einsum` `auto` / `greedy` | 8.556 | 20.62 | 2.5 ms | baseline | n/a |
| `cotengra` HyperOpt 50 ms | 7.705 | 19.55 | 71.0 ms | baseline | n/a |
| `cotengra` HyperOpt 250 ms | 7.485 | 18.73 | 269.6 ms | baseline | n/a |

On the 10 small random graphs (24–36 tensors), where unpolished 1-shot rules can lose to `opt_einsum` `"auto"`, universal `k=5` polish lifts `einpath` `1shot` to **2.27× fewer FLOPs with 10 / 0 / 0 wins** over `auto` at +0.09 ms overhead.

### 2. Google Sycamore-53 (`m = 10, 12, 14, 16, 18, 20`, 170–385 tensors)

| Method | Mean `log10(FLOPs)` | Mean `log2(peak)` | `m=20` `log10(FLOPs)` (peak) | Mean `2^28` sliced `log10` (`SliceFinder`) | Mean search time |
|---|---:|---:|---|---:|---:|
| `opt_einsum` greedy | 23.085 | 55.83 | 30.705 (71) | not run | 17.2 ms |
| `cotengra` greedy (1-shot) | 24.589 | 70.33 | 24.389 (74) | not run | 5.8 ms |
| `einpath` `raw_1shot` | 18.699 | 46.67 | 22.697 (55) | 20.107 | **6.7 ms** |
| `einpath` `1shot` *(default)* | 18.024 | 45.50 | 22.676 (55) | 19.466 | **7.3 ms** |
| `einpath` `fast` (50 ms) | 17.204 | 45.83 | 20.333 (55) | not run | 55.1 ms |
| `einpath` `balanced` (250 ms) | 16.637 | 45.33 | 20.333 (55) | 19.956 | 232.4 ms |
| `cotengra` HyperOpt 250 ms | 16.467 | 45.17 | 20.125 (59) | 18.977 | 395.3 ms |
| `cotengra` HyperOpt 2000 ms | 15.835 | 44.17 | 18.831 (54) | 21.258 | 2,387.9 ms |
| **`einpath` (`raw_1shot`) + `cotengra` `k=8`** | **15.726** | **44.17** | 19.619 (54) | **18.192** | **146.4 ms** |
| **`einpath` (`1shot`) + `cotengra` `k=8`** | 15.852 | 44.33 | **18.577 (53)** | 18.581 | **167.0 ms** |

With interleaved `slice_and_reconfigure` at `2^28`, `einpath` (`1shot`) + `cotengra` `k=8` reaches **17.637** mean `log10(FLOPs)` (`m=20`: `25.958`) versus `19.443` (`m=20`: `31.911`) for 2-second `cotengra`.

The opt-in `linear30` rule helps here only while the circuit stays unsliced: `1shot` gives 15.307 against 18.024 for `compact`. After slicing at `2^28` it is much worse: 20.835 against 19.465 with `SliceFinder` (about 23× more FLOPs) and 19.829 against 17.837 with `slice_and_reconfigure` (about 98× more; that function takes no seed, and a second run gave about 120×). Keep `compact` for circuits you plan to slice.

### 3. PACE 2017 Treewidth (`n=26`) & `#SAT` / Model Counting (`n=24`)

| Method | PACE 2017 `log10` | PACE `tw_ub` | PACE ms | `#SAT` `log10` | `#SAT` `tw_ub` | `#SAT` ms |
|---|---:|---:|---:|---:|---:|---:|
| `opt_einsum` greedy | 7.908 | 23.73 | 14.1 | 7.801 | 22.38 | 15.7 |
| `einpath` `1shot` *(default)* | 7.024 | 20.42 | 15.5 | 7.185 | 20.42 | 64.2 |
| `einpath` `balanced` (250 ms) | 6.678 | 18.85 | 223.4 | 6.998 | 19.58 | 245.3 |
| `einpath` `1shot` + `cotengra` `k=8` | 6.629 | 18.46 | 208.4 | 6.893 | 18.96 | 242.0 |
| `cotengra` HyperOpt 250 ms | 7.667 | 21.85 | 683.7 | 7.959 | 22.29 | 560.7 |
| `cotengra` HyperOpt 2000 ms | 6.999 | 19.46 | 2,196.3 | 7.013 | 19.21 | 2,168.5 |
| `MinFill` + `cotengra` `k=8` | 6.446 | 18.23 | 228.8 | 6.828 | 18.54 | 191.1 |
| **`einpath` `variant="linear30"` `1shot` + `cotengra` `k=8`** *(v0.2, opt-in, experimental)* | **6.279** | **17.00** | 209.7 | 6.791 | 18.46 | 290.8 |

*The `linear30` row's times come from a separate, busier run; in that same run `MinFill` + `cotengra` `k=8` took 248.2 ms (PACE) and 205.0 ms (`#SAT`). On PACE the `linear30` row beats `MinFill` + `k=8` on 19 of 26 graphs (paired bootstrap p = 0.028, uncorrected); on `#SAT` the difference is not statistically significant (p = 0.48).*

## When to use `einpath`, and when to use something else

**Use `einpath` when:**
- You want a drop-in `opt_einsum` replacement that is ~1 ms (`1shot`) and dramatically better than `greedy` or `auto` on 20–500-tensor networks (quantum circuits, PEPS/Ising lattices, factorized ML layers, sparse hypergraphs).
- You have a 50–250 ms budget (`mode="fast"` / `"balanced"`) and want low FLOPs plus lower peak memory without heavy dependencies.
- You already use `cotengra` and want a fast ~7 ms initializer (`einpath.cotengra_reconfigure`) that pairs with `cotengra`'s `k=8` reconfiguration and `SliceFinder` to reach 2-second-oracle quality in ~150–170 ms.

**Use something else when:**
- **Uniform `d=2` graph treewidth or `#SAT` primal graphs with the default rule:** with `compact`, classic `MinFill + k=8` is stronger on PACE 2017 (`6.45` vs `6.63` log10 FLOPs) and `#SAT` (`6.83` vs `6.89`). Since v0.2 the experimental `variant="linear30"` plus `cotengra` `k=8` reaches `6.28` on PACE (better than `MinFill + k=8` on 19 of 26 graphs, p = 0.028 uncorrected) and `6.79` on `#SAT` (no statistically significant difference).
- **Multi-second unsliced budgets on large general networks:** If you have 2–10+ seconds per network to search for an unsliced tree, `cotengra`'s full KaHyPar + reconfiguration portfolio wins unless you seed it with `einpath`.
- **Very large regular lattices (thousands of tensors):** Since v0.2 the C99 engine runs up to 16,384 tensors and 32,768 indices; beyond that it falls back to greedy with a `RuntimeWarning`. On the 50×50 2D and 16×16×16 3D lattices I tested, the default rule's own path was worse than `opt_einsum`'s greedy, so above 2,048 tensors or indices einpath also computes the greedy path and keeps whichever needs fewer FLOPs (`SearchStats.greedy_guard` reports this). That costs planning time: 3.25 s against 0.78 s for plain greedy on the 16×16×16 lattice, where greedy's own path won anyway. On a 91×91 lattice, on geometric hypergraphs with 6,000 and 12,000 tensors, and on a 16,384-tensor tree with loops, einpath's own path won. Do not use `linear30` here: on the 16,384-tensor tree with loops it gave 58× more FLOPs than `compact` (also worse than greedy), and on the 16×16×16 lattice it found a much cheaper path but one pass took 179 s against 1.8 s for `compact`. On the 91×91 lattice one pass took about 110 s against about 2 s, and its path needed about 10^5 times more FLOPs.

## License

Apache License 2.0. Copyright 2026 Blake Jacobs.
