"""Drop-in tensor contraction path optimizer for opt_einsum and standalone use.

    import opt_einsum as oe
    import einpath

    out = oe.contract("ab,bc,cd->ad", x, y, z, optimize=einpath.Optimizer())

Also works standalone with zero external dependencies via ``einpath.find_path(...)``.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import math
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from einpath._engine import (
    MAX_INDICES,
    MAX_TENSORS,
    MODE_MULTISTART,
    MODE_SINGLE,
    RULE_COMPACT,
    RULE_LINEAR,
    RULE_LINEAR_X,
    RULE_PRIMARY,
    EngineCapacityError,
    get_c_lib,
    run_c_engine,
)
from einpath._fallback import run_python_engine
from einpath._rules import (
    LINEAR_CONTROL_WEIGHTS,
    LINEAR_X_CONTROL_WEIGHTS,
    NUM_FEATURES,
    NUM_FEATURES_V1,
)

try:
    from opt_einsum.paths import PathOptimizer as _BaseOptimizer
except ImportError:  # pragma: no cover - verified explicitly in bare-import tests

    class _BaseOptimizer:  # type: ignore[no-redef]
        """Minimal base when opt_einsum is not installed."""


Mode = Literal["1shot", "raw_1shot", "fast", "balanced"]
Variant = Literal["compact", "primary", "linear", "linear30"]
Backend = Literal["auto", "c", "python"]
PathFormat = Literal["linear", "ssa"]
Path = list[tuple[int, ...]]
Term = frozenset[Any]

DEFAULT_SEED = 20261223
_EXACT_TENSORS = 7
# v0.1.0 engine cap. Above it v0.1.0 returned opt_einsum's greedy path; v0.2 runs the engine there
# and also computes the same greedy path (with the built-in copy below), keeping whichever has fewer
# exact FLOPs ("greedy guard"). Standard sizes are untouched (bit-exact with v0.1.0).
LEGACY_ENGINE_CAP = 2048
# Up to this many tensors a memory-limited greedy path is opt_einsum's own memory-limited greedy
# (copied below). That search costs O(n^3) and recurses once per step in opt_einsum, so larger
# networks use the plain greedy path trimmed to the memory limit instead.
_BRANCH_GREEDY_MAX_TENSORS = 512
_UNLIMITED: frozenset[Any] = frozenset({None, -1, math.inf})

_RULE_IDS: dict[str, int] = {
    "compact": RULE_COMPACT,
    "primary": RULE_PRIMARY,
    "linear": RULE_LINEAR,
    "linear30": RULE_LINEAR_X,
}

_LINEAR_DEFAULTS: dict[str, tuple[tuple[float, ...], int]] = {
    "linear": (LINEAR_CONTROL_WEIGHTS, NUM_FEATURES_V1),
    "linear30": (LINEAR_X_CONTROL_WEIGHTS, NUM_FEATURES),
}


@dataclass(frozen=True)
class _ModeConfig:
    engine_mode: int
    max_restarts: int
    reconf_k: int
    reconf_sweeps: int
    budget_ms: float


_MODES: dict[str, _ModeConfig] = {
    "1shot": _ModeConfig(MODE_SINGLE, 1, 5, 2, 0.0),
    "raw_1shot": _ModeConfig(MODE_SINGLE, 1, 0, 0, 0.0),
    "fast": _ModeConfig(MODE_MULTISTART, 100_000, 7, 3, 50.0),
    "balanced": _ModeConfig(MODE_MULTISTART, 100_000, 7, 3, 250.0),
}


@dataclass(frozen=True)
class SearchStats:
    """Summary of the last contraction path search."""

    backend: Literal["c", "python", "fallback_greedy"]
    restarts: int
    reconf_swaps: int
    wall_ms: float
    memory_limited: bool = False
    log10_flops: float | None = None
    log2_peak: float | None = None
    greedy_guard: bool = False


def _linear_to_ssa(n_tensors: int, path: Sequence[tuple[int, ...]]) -> list[tuple[int, int]]:
    """Convert an opt_einsum linear path of pairwise steps to SSA pairs."""
    ids = list(range(n_tensors))
    nxt = n_tensors
    ssa: list[tuple[int, int]] = []
    for step in path:
        if len(step) != 2:
            raise ValueError("only pairwise linear paths can be converted to SSA")
        i, j = sorted(step)
        b = ids.pop(j)
        a = ids.pop(i)
        ssa.append((a, b))
        ids.append(nxt)
        nxt += 1
    return ssa


def _ssa_exact_cost(
    terms: Sequence[Term], out: Term, size_dict: Mapping[Any, int], ssa: Sequence[tuple[int, int]]
) -> tuple[int, int]:
    """Exact integer (total FLOPs, peak intermediate size) of an SSA path (product-of-dims model)."""
    remaining = Counter(ix for t in terms for ix in t)
    legs: dict[int, Term] = dict(enumerate(terms))
    nxt = len(terms)
    total = 0
    peak = max((math.prod(int(size_dict[ix]) for ix in t) for t in terms), default=1)
    for u, v in ssa:
        lu = legs.pop(u)
        lv = legs.pop(v)
        involved = lu | lv
        total += math.prod(int(size_dict[ix]) for ix in involved)
        res = []
        for ix in involved:
            cnt = (ix in lu) + (ix in lv)
            keep = ix in out or remaining[ix] > cnt
            remaining[ix] += (1 if keep else 0) - cnt
            if keep:
                res.append(ix)
        rset = frozenset(res)
        peak = max(peak, math.prod(int(size_dict[ix]) for ix in rset))
        legs[nxt] = rset
        nxt += 1
    return total, peak


def ssa_to_linear(n_tensors: int, ssa_path: Sequence[tuple[int, ...]]) -> Path:
    """Convert static-single-assignment contraction pairs to opt_einsum linear indices."""
    # New ids are larger than every live id, so the live list stays sorted and a binary search
    # finds each position (a per-step lookup table would cost O(n^2) on large networks).
    active_ids = list(range(n_tensors))
    out: Path = []
    next_id = n_tensors
    for step in ssa_path:
        positions = []
        for nid in step:
            pos = bisect.bisect_left(active_ids, nid)
            if pos == len(active_ids) or active_ids[pos] != nid:
                raise KeyError(nid)
            positions.append(pos)
        positions.sort()
        out.append(tuple(positions))
        for p in reversed(positions):
            active_ids.pop(p)
        active_ids.append(next_id)
        next_id += 1
    return out


def _searched_labels(terms: list[Term], size_dict: Mapping[Any, int]) -> list[Any]:
    """Return non-trivial indices in a deterministic order.

    Indices of size <= 1 contribute zero log-cost; indices shared by every tensor multiply every
    step identically and would otherwise turn the adjacency graph into a clique.
    """
    on_every_tensor = frozenset.intersection(*terms)
    labels = [
        ix for ix in frozenset().union(*terms) - on_every_tensor if int(size_dict[ix]) > 1
    ]
    try:
        return sorted(labels)
    except TypeError:
        return sorted(labels, key=repr)


def _encode_csr(
    terms: list[Term], out: Term, size_dict: Mapping[Any, int], labels: list[Any]
) -> tuple[list[int], list[int], list[int], list[float], list[int]]:
    position = {ix: i for i, ix in enumerate(labels)}
    offsets = [0]
    flat: list[int] = []
    for term in terms:
        flat.extend(sorted(position[ix] for ix in term if ix in position))
        offsets.append(len(flat))
    sizes = [int(size_dict[ix]) for ix in labels]
    idx_dim = [min(d, 2**31 - 1) for d in sizes]
    idx_log2 = [math.log2(float(d)) for d in sizes]
    idx_is_output = [1 if ix in out else 0 for ix in labels]
    return offsets, flat, idx_dim, idx_log2, idx_is_output


def _trim_to_memory_limit(
    terms: list[Term], out: Term, size_dict: Mapping[Any, int], ssa_path: Path, limit: int
) -> Path:
    """Keep every contraction step whose subtree fits within ``limit``; merge the remainder."""
    uses = Counter(ix for term in terms for ix in term)
    legs = list(terms)
    new_id: list[int | None] = list(range(len(terms)))
    pending = set(range(len(terms)))
    trimmed: Path = []
    for step in ssa_path:
        a, b = step[0], step[1]
        uses.subtract(legs[a])
        uses.subtract(legs[b])
        result = frozenset(ix for ix in legs[a] | legs[b] if ix in out or uses[ix] > 0)
        uses.update(result)
        legs.append(result)
        id_a, id_b = new_id[a], new_id[b]
        size = math.prod(int(size_dict[ix]) for ix in result)
        if id_a is None or id_b is None or size > limit:
            new_id.append(None)
            continue
        nid = len(terms) + len(trimmed)
        new_id.append(nid)
        pending -= {id_a, id_b}
        pending.add(nid)
        trimmed.append((id_a, id_b))
    if len(pending) == 1 or len(trimmed) == len(ssa_path) - 1:
        return ssa_path
    return [*trimmed, tuple(sorted(pending))]


def _step_flops(involved: frozenset[Any], inner: bool, n_picked: int, size_dict: Mapping[Any, int]) -> int:
    total = math.prod(int(size_dict[ix]) for ix in involved)
    return total * 2 if (inner and n_picked >= 2) else total


def _total_flops(terms: list[Term], out: Term, size_dict: Mapping[Any, int], path: Path) -> int:
    remaining = list(terms)
    uses = Counter(ix for t in terms for ix in t)  # live tensors holding each index
    total = 0
    for step in path:
        picked = [remaining.pop(i) for i in sorted(step, reverse=True)]
        involved = frozenset[Any]().union(*picked)
        for t in picked:
            uses.subtract(t)
        result = frozenset(ix for ix in involved if ix in out or uses[ix] > 0)
        uses.update(result)
        total += _step_flops(involved, bool(involved - result), len(picked), size_dict)
        remaining.append(result)
    return total


# ---------------------------------------------------------------------------------------------
# Built-in greedy search: the reference path of the greedy guard and the path of every fallback
# ---------------------------------------------------------------------------------------------
# These are dependency-free copies of opt_einsum 3.4's greedy searches. They follow it step by step,
# including its tie-breaking, so they return the same paths (the test suite checks this), and the
# guard and the fallbacks behave the same whether or not opt_einsum is installed.


def _size(ixs: Iterable[Any], sizes: Mapping[Any, int]) -> int:
    total = 1
    for ix in ixs:
        total *= sizes[ix]
    return total


def _int_sizes(terms: Sequence[Term], size_dict: Mapping[Any, int]) -> dict[Any, int]:
    return {ix: int(size_dict[ix]) for ix in frozenset().union(*terms)}


def _greedy_ssa(terms: Sequence[Term], out: Term, sizes: Mapping[Any, int]) -> list[tuple[int, int]]:
    """Greedy SSA path, the same as ``opt_einsum.paths.greedy`` without a memory limit.

    Three stages: multiply duplicate inputs, repeatedly contract the pair that shrinks memory the
    most (ties broken by tensor id), then join what is left with outer products.
    """
    # An index on every tensor can only be summed at the very end, so it acts like an output.
    output = out | frozenset.intersection(*terms)
    remaining: dict[Term, int] = {}
    ssa_ids = itertools.count(len(terms))
    ssa_path: list[tuple[int, int]] = []
    for ssa_id, key in enumerate(terms):
        if key in remaining:
            ssa_path.append((remaining[key], ssa_id))
            remaining[key] = next(ssa_ids)
        else:
            remaining[key] = ssa_id

    dim_to_keys: defaultdict[Any, set[Term]] = defaultdict(set)
    for key in remaining:
        for dim in key - output:
            dim_to_keys[dim].add(key)
    ref2 = {dim for dim, keys in dim_to_keys.items() if len(keys) >= 2} - output
    ref3 = {dim for dim, keys in dim_to_keys.items() if len(keys) >= 3} - output
    footprints = {key: _size(key, sizes) for key in remaining}

    def candidate(k1: Term, k2: Term) -> tuple[tuple[int, int, int], Term, Term, Term]:
        either = k1 | k2
        two = k1 & k2
        k12 = (either & output) | (two & ref3) | ((either - two) & ref2)
        cost = _size(k12, sizes) - footprints[k1] - footprints[k2]
        id1, id2 = remaining[k1], remaining[k2]
        if id1 > id2:
            k1, id1, k2, id2 = k2, id2, k1, id1
        return (cost, id2, id1), k1, k2, k12

    queue: list[tuple[tuple[int, int, int], Term, Term, Term]] = []
    for dim_keys in dim_to_keys.values():
        keys = sorted(dim_keys, key=remaining.__getitem__)
        for i, k1 in enumerate(keys[:-1]):
            heapq.heappush(queue, min(candidate(k1, k2) for k2 in keys[i + 1 :]))

    while queue:
        _, k1, k2, k12 = heapq.heappop(queue)
        if k1 not in remaining or k2 not in remaining:
            continue  # stale candidate
        ssa_id1 = remaining.pop(k1)
        ssa_id2 = remaining.pop(k2)
        for dim in k1 - output:
            dim_to_keys[dim].remove(k1)
        for dim in k2 - output:
            dim_to_keys[dim].remove(k2)
        ssa_path.append((ssa_id1, ssa_id2))
        if k12 in remaining:
            ssa_path.append((remaining[k12], next(ssa_ids)))
        else:
            for dim in k12 - output:
                dim_to_keys[dim].add(k12)
        remaining[k12] = next(ssa_ids)
        for dim in k1 | (k2 - output):  # opt_einsum updates exactly these reference counts
            count = len(dim_to_keys[dim])
            if count <= 1:
                ref2.discard(dim)
                ref3.discard(dim)
            elif count == 2:
                ref2.add(dim)
                ref3.discard(dim)
            else:
                ref2.add(dim)
                ref3.add(dim)
        footprints[k12] = _size(k12, sizes)
        k2s = {k for dim in k12 for k in dim_to_keys[dim]}
        k2s.discard(k12)
        if k2s:
            heapq.heappush(queue, min(candidate(k12, k) for k in k2s))

    final = [(_size(key & output, sizes), ssa_id, key) for key, ssa_id in remaining.items()]
    heapq.heapify(final)
    _, ssa_id1, k1 = heapq.heappop(final)
    while final:
        _, ssa_id2, k2 = heapq.heappop(final)
        ssa_path.append((min(ssa_id1, ssa_id2), max(ssa_id1, ssa_id2)))
        k12 = (k1 | k2) & output
        _, ssa_id1, k1 = heapq.heappushpop(final, (_size(k12, sizes), next(ssa_ids), k12))
    return ssa_path


def _branch_greedy_ssa(
    terms: Sequence[Term], out: Term, sizes: Mapping[Any, int], limit: int
) -> list[tuple[int, ...]]:
    """Memory-limited greedy SSA path, the same as ``opt_einsum.paths.greedy`` with a memory limit.

    opt_einsum answers that call with a one-branch depth-first search (``branch(nbranch=1)``) that
    recurses once per contraction. This copy runs the same search as a loop, so it has no recursion
    limit, and it keeps a count of index uses so each candidate costs O(legs) instead of O(n).
    """
    inputs: tuple[Term, ...] = tuple(terms)
    size_cache: dict[Term, int] = {k: _size(k, sizes) for k in inputs}
    result_cache: dict[tuple[Term, Term], tuple[Term, int]] = {}
    uses = Counter(ix for t in inputs for ix in t)  # tensors still to contract holding each index
    best_flops: float = math.inf
    best_size: float = math.inf
    best_path: tuple[tuple[int, ...], ...] | None = None
    best_progress: dict[int, float] = {}
    path: tuple[tuple[int, ...], ...] = ()
    remaining = set(range(len(inputs)))
    flops = 0
    size = 0
    while len(remaining) > 1:
        level = len(inputs)
        oversize_flops: int | None = None
        candidates: list[tuple[int, int, int, int, tuple[int, int], Term]] = []
        for include_outer in (False, True):
            if include_outer and candidates:
                break
            for i, j in itertools.combinations(remaining, 2):
                if i > j:
                    i, j = j, i
                k1, k2 = inputs[i], inputs[j]
                if not include_outer and k1.isdisjoint(k2):
                    continue
                hit = result_cache.get((k1, k2))
                if hit is None:
                    either = k1 | k2
                    k12 = frozenset(
                        ix for ix in either if ix in out or uses[ix] > (ix in k1) + (ix in k2)
                    )
                    inner = not (k1 & k2) <= k12
                    hit = result_cache[(k1, k2)] = (k12, _size(either, sizes) * (2 if inner else 1))
                k12, flops12 = hit
                size12 = size_cache.get(k12)
                if size12 is None:
                    size12 = size_cache[k12] = _size(k12, sizes)
                new_flops = flops + flops12
                new_size = max(size, size12)
                if not (new_flops, new_size) < (best_flops, best_size):
                    continue
                progress = best_progress.get(level, math.inf)
                if new_flops < progress:
                    best_progress[level] = new_flops
                elif new_flops > 4 * progress:
                    continue
                if size12 > limit:
                    # Too big: end this path with one step that contracts everything left.
                    if oversize_flops is None:
                        live = frozenset(ix for ix, c in uses.items() if c > 0)
                        factor = max(1, len(remaining) - 1) + (1 if live - out else 0)
                        oversize_flops = _size(live, sizes) * factor
                    if flops + oversize_flops < best_flops:
                        best_flops = flops + oversize_flops
                        best_path = (*path, tuple(remaining))
                    continue
                cost = size12 - size_cache[k1] - size_cache[k2]
                candidates.append((cost, flops12, new_flops, new_size, (i, j), k12))
        if not candidates:
            break
        _, _, flops, size, (i, j), k12 = min(candidates)
        uses.subtract(inputs[i])
        uses.subtract(inputs[j])
        uses.update(k12)
        path = (*path, (i, j))
        remaining = (remaining - {i, j}) | {len(inputs)}
        inputs = (*inputs, k12)
    else:
        best_path = path
    if best_path is None:  # not reachable: every level either continues or records an end step
        best_path = (*path, tuple(remaining))
    return list(best_path)


def _sorted_pairs(ssa: Sequence[tuple[int, ...]]) -> list[tuple[int, int]]:
    return [(min(a, b), max(a, b)) for a, b in ssa]


def _greedy_path(terms: list[Term], out: Term, size_dict: Mapping[Any, int], limit: int | None) -> Path:
    """Greedy path in linear format: opt_einsum's ``greedy`` (or, above 512 tensors with a memory
    limit, the plain greedy path trimmed to that limit)."""
    sizes = _int_sizes(terms, size_dict)
    n = len(terms)
    if limit is None:
        return ssa_to_linear(n, _greedy_ssa(terms, out, sizes))
    if n <= _BRANCH_GREEDY_MAX_TENSORS:
        return ssa_to_linear(n, _branch_greedy_ssa(terms, out, sizes, limit))
    ssa = _sorted_pairs(_greedy_ssa(terms, out, sizes))
    return ssa_to_linear(n, _trim_to_memory_limit(terms, out, sizes, list(ssa), limit))


_CAPACITY_HINTS = {
    "graph_exceeds_engine_limits": "the network exceeds the engine limits",
    "out_of_memory": "the engine could not allocate enough memory",
    "graph_exceeds_engine_work_limit": (
        "the engine's work guard rejected the network: a very dense hyperedge, a tensor that "
        "touches thousands of others, or many disconnected pieces would make the search too slow"
    ),
}


def _capacity_reason(exc: EngineCapacityError) -> str:
    text = str(exc)
    for name, hint in _CAPACITY_HINTS.items():
        if text.endswith(name):
            return f"{text} ({hint})"
    return text


def _validate_terms(inputs: Sequence[Collection[Any]], output: Collection[Any]) -> tuple[list[Term], Term]:
    terms = [frozenset(term) for term in inputs]
    out = frozenset(output)
    if not terms:
        raise ValueError("at least one input term is needed")
    unknown = out.difference(*terms)
    if unknown:
        raise ValueError(f"output indices {sorted(map(str, unknown))} appear in no input")
    return terms, out


class Optimizer(_BaseOptimizer):
    """Drop-in ``opt_einsum`` path optimizer powered by einpath's C99/Python contraction engine.

    Parameters
    ----------
    mode:
        - ``"1shot"`` (default): deterministic 1-pass contraction plus fast ``k=5`` local subtree
          cleanup (or exact ``k=7`` DP for ``<= 7`` tensors).
        - ``"raw_1shot"``: pure deterministic 1-pass contraction with zero DP cleanup.
        - ``"fast"``: 50 ms multi-start search with ``k=7`` DP polish on the top-4 diverse trees.
        - ``"balanced"``: 250 ms multi-start search with ``k=7`` DP polish on the top-4 diverse trees.
    variant:
        ``"compact"`` (default, 10-line nonlinear rule), ``"primary"``, ``"linear"`` (24-feature
        linear rule for custom weights), or ``"linear30"`` (experimental and opt-in: a 30-feature
        linear rule that adds six exact MinFill / min-degree features; it helps on graph-like
        networks but makes sliced circuits and large regular lattices much worse, see the README).
    time_budget_ms:
        Optional custom wall-clock budget in milliseconds. When set to a positive number, enables
        multi-start search with that budget regardless of ``mode``.
    polish_k:
        Optional override for local exact subtree DP size (``0`` disables polish; max ``7``).
    seed:
        Deterministic PRNG seed for multi-start restarts.
    backend:
        ``"auto"`` (C99 when available, otherwise pure-Python fallback), ``"c"``, or ``"python"``.
    weights:
        Optional weight vector for the linear variants (24 elements for ``"linear"``, 30 for
        ``"linear30"``; defaults to the pre-fitted CMA-ES linear control weights).

    Networks above 2,048 tensors or indices also get the plain greedy path, and the result is
    whichever has fewer exact FLOPs. Networks the engine cannot take (more than 16,384 tensors or
    32,768 indices, a graph its work guard rejects, or an allocation failure) get the greedy path
    with a ``RuntimeWarning``. The greedy path is einpath's built-in copy of ``opt_einsum``'s
    default greedy, so this works the same with or without ``opt_einsum`` installed, for
    ``Optimizer``, ``find_path`` and the ``cotengra`` bridge alike.

    Path finding keeps no state between calls, so one ``Optimizer`` can serve several threads.
    ``last_search`` is overwritten by every call, though: if you read it, give each thread its own
    ``Optimizer``.
    """

    def __init__(
        self,
        mode: Mode = "1shot",
        variant: Variant = "compact",
        *,
        time_budget_ms: float | None = None,
        polish_k: int | None = None,
        seed: int = DEFAULT_SEED,
        backend: Backend = "auto",
        weights: Sequence[float] | None = None,
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {get_args(Mode)}, got {mode!r}")
        if variant not in _RULE_IDS:
            raise ValueError(f"variant must be one of {get_args(Variant)}, got {variant!r}")
        if backend not in get_args(Backend):
            raise ValueError(f"backend must be one of {get_args(Backend)}, got {backend!r}")
        if time_budget_ms is not None and time_budget_ms < 0.0:
            raise ValueError(f"time_budget_ms must be non-negative, got {time_budget_ms!r}")
        if polish_k is not None and not (0 <= polish_k <= 7):
            raise ValueError(f"polish_k must be in 0..7, got {polish_k!r}")
        if variant in _LINEAR_DEFAULTS:
            default_w, n_w = _LINEAR_DEFAULTS[variant]
            w = tuple(default_w if weights is None else (float(x) for x in weights))
            if len(w) != n_w:
                raise ValueError(f"weights must have length {n_w} for variant={variant!r}, got {len(w)}")
            if not all(math.isfinite(x) for x in w):
                raise ValueError("weights must be finite")
            self._weights: tuple[float, ...] | None = w
        elif weights is not None:
            raise ValueError("weights may only be supplied when variant is 'linear' or 'linear30'")
        else:
            self._weights = None

        self.mode = mode
        self.variant = variant
        self.time_budget_ms = time_budget_ms
        self.polish_k = polish_k
        self.seed = int(seed)
        self.backend = backend
        self.last_search: SearchStats | None = None

        if backend == "c":
            if get_c_lib() is None:
                raise RuntimeError("C99 backend was explicitly requested but is unavailable")
        elif backend == "auto":
            # Warm/compile the C99 library during initialization instead of inside the first search.
            get_c_lib()

    def __repr__(self) -> str:
        return (
            f"Optimizer(mode={self.mode!r}, variant={self.variant!r}, "
            f"time_budget_ms={self.time_budget_ms!r}, polish_k={self.polish_k!r}, "
            f"backend={self.backend!r}, seed={self.seed})"
        )

    def _resolve_config(self, n_tensors: int) -> _ModeConfig:
        base = _MODES[self.mode]
        if self.time_budget_ms is not None and self.time_budget_ms > 0.0:
            rk = 7 if self.polish_k is None else self.polish_k
            sweeps = 2 if rk <= 5 else 3
            return _ModeConfig(MODE_MULTISTART, 100_000, rk, sweeps, float(self.time_budget_ms))
        if self.mode == "raw_1shot":
            rk = 0 if self.polish_k is None else self.polish_k
            return _ModeConfig(MODE_SINGLE, 1, rk, 2 if rk > 0 else 0, 0.0)
        if n_tensors <= _EXACT_TENSORS:
            rk = _EXACT_TENSORS if self.polish_k is None else self.polish_k
            return _ModeConfig(MODE_SINGLE, 1, rk, 2 if rk > 0 else 0, 0.0)
        rk = base.reconf_k if self.polish_k is None else self.polish_k
        sweeps = base.reconf_sweeps if self.polish_k is None else (2 if rk <= 5 else 3)
        return _ModeConfig(base.engine_mode, base.max_restarts, rk, sweeps, base.budget_ms)

    def search_ssa(
        self,
        inputs: Sequence[Collection[Any]],
        output: Collection[Any],
        size_dict: Mapping[Any, int],
        *,
        _flags: int = 0,
    ) -> tuple[list[tuple[int, int]], SearchStats]:
        """Return ``(ssa_path, SearchStats)``; step ``k`` of the SSA path creates node ``n + k``.

        Networks the engine cannot take get the built-in greedy path with a ``RuntimeWarning``,
        exactly as in ``__call__``.
        """
        t0 = time.perf_counter()
        terms, out = _validate_terms(inputs, output)
        ssa, stats = self._plan(terms, out, size_dict, t0, _flags)
        if ssa is None:
            ssa = _sorted_pairs(_greedy_ssa(terms, out, _int_sizes(terms, size_dict)))
            stats = SearchStats("fallback_greedy", 1, 0, (time.perf_counter() - t0) * 1000.0)
        self.last_search = stats
        return ssa, stats

    def _plan(
        self, terms: list[Term], out: Term, size_dict: Mapping[Any, int], t0: float, flags: int
    ) -> tuple[list[tuple[int, int]] | None, SearchStats]:
        """Shared planner behind ``search_ssa``, ``__call__``, ``find_path`` and the cotengra bridge.

        Returns ``(None, stats)`` after warning when the engine cannot take the network; the
        caller then builds the greedy fallback path (with or without a memory limit).
        """
        n = len(terms)
        if n == 1:
            return [], SearchStats("python", 1, 0, (time.perf_counter() - t0) * 1000.0)
        if n == 2:
            return [(0, 1)], SearchStats("python", 1, 0, (time.perf_counter() - t0) * 1000.0)

        labels = _searched_labels(terms, size_dict)
        if n > MAX_TENSORS or len(labels) > MAX_INDICES:
            reason = (
                f"{n} tensors with {len(labels)} indices exceed einpath's engine limits "
                f"({MAX_TENSORS} tensors, {MAX_INDICES} indices)"
            )
        else:
            try:
                ssa, stats = self._run_engine(terms, out, size_dict, labels, t0, flags)
            except EngineCapacityError as exc:
                reason = _capacity_reason(exc)
            else:
                if n > LEGACY_ENGINE_CAP or len(labels) > LEGACY_ENGINE_CAP:
                    ssa, stats = self._greedy_guard(terms, out, size_dict, ssa, stats, t0)
                return ssa, stats
        # stacklevel 4: warn <- _plan <- search_ssa / __call__ <- the caller
        warnings.warn(f"{reason}; falling back to greedy search", RuntimeWarning, stacklevel=4)
        return None, SearchStats("fallback_greedy", 1, 0, (time.perf_counter() - t0) * 1000.0)

    def _run_engine(
        self,
        terms: list[Term],
        out: Term,
        size_dict: Mapping[Any, int],
        labels: list[Any],
        t0: float,
        flags: int,
    ) -> tuple[list[tuple[int, int]], SearchStats]:
        n = len(terms)
        offsets, flat, idx_dim, idx_log2, idx_is_output = _encode_csr(terms, out, size_dict, labels)
        cfg = self._resolve_config(n)
        rule_id = _RULE_IDS[self.variant]

        use_c = self.backend == "c" or (self.backend == "auto" and get_c_lib() is not None)
        if use_c:
            ssa, res = run_c_engine(
                n,
                len(labels),
                offsets,
                flat,
                idx_dim,
                idx_log2,
                idx_is_output,
                mode=cfg.engine_mode,
                rule_id=rule_id,
                weights=self._weights,
                max_restarts=cfg.max_restarts,
                reconf_k=cfg.reconf_k,
                reconf_sweeps=cfg.reconf_sweeps,
                max_time_ms=cfg.budget_ms,
                seed=self.seed,
                flags=flags,
            )
            return ssa, SearchStats(
                backend="c",
                restarts=int(res.restarts_run),
                reconf_swaps=int(res.reconf_swaps),
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=False,
                log10_flops=float(res.log10_flops),
                log2_peak=float(res.log2_peak),
            )
        ssa, res_py = run_python_engine(
            n,
            len(labels),
            offsets,
            flat,
            idx_dim,
            idx_log2,
            idx_is_output,
            mode=cfg.engine_mode,
            rule_id=rule_id,
            weights=self._weights,
            max_restarts=cfg.max_restarts,
            reconf_k=cfg.reconf_k,
            reconf_sweeps=cfg.reconf_sweeps,
            max_time_ms=cfg.budget_ms,
            seed=self.seed,
        )
        return ssa, SearchStats(
            backend="python",
            restarts=res_py.restarts_run,
            reconf_swaps=res_py.reconf_swaps,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            memory_limited=False,
            log10_flops=res_py.log10_flops,
            log2_peak=res_py.log2_peak,
        )

    def _greedy_guard(
        self,
        terms: list[Term],
        out: Term,
        size_dict: Mapping[Any, int],
        ssa: list[tuple[int, int]],
        stats: SearchStats,
        t0: float,
    ) -> tuple[list[tuple[int, int]], SearchStats]:
        """Above the v0.1.0 cap, keep the engine path unless the greedy path is strictly cheaper."""
        g_ssa = _sorted_pairs(_greedy_ssa(terms, out, _int_sizes(terms, size_dict)))
        e_cost = _ssa_exact_cost(terms, out, size_dict, ssa)
        g_cost = _ssa_exact_cost(terms, out, size_dict, g_ssa)
        if g_cost >= e_cost:
            return ssa, SearchStats(
                backend=stats.backend,
                restarts=stats.restarts,
                reconf_swaps=stats.reconf_swaps,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=stats.memory_limited,
                log10_flops=stats.log10_flops,
                log2_peak=stats.log2_peak,
            )
        return g_ssa, SearchStats(
            backend=stats.backend,
            restarts=stats.restarts,
            reconf_swaps=stats.reconf_swaps,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            memory_limited=stats.memory_limited,
            log10_flops=math.log10(max(1, g_cost[0])),
            log2_peak=math.log2(max(1, g_cost[1])),
            greedy_guard=True,
        )

    def __call__(
        self,
        inputs: Sequence[Collection[Any]],
        output: Collection[Any],
        size_dict: Mapping[Any, int],
        memory_limit: int | None = None,
    ) -> Path:
        """Return a contraction path in ``opt_einsum``'s recycled-position (linear) format."""
        t0 = time.perf_counter()
        terms, out = _validate_terms(inputs, output)
        if len(terms) <= 2:
            path = [tuple(range(len(terms)))]
            self.last_search = SearchStats("c" if (self.backend != "python" and get_c_lib()) else "python", 1, 0, (time.perf_counter() - t0) * 1000.0)
            return path

        limit = None if memory_limit in _UNLIMITED else int(memory_limit)
        ssa_path, stats = self._plan(terms, out, size_dict, t0, 0)
        if ssa_path is None:
            path = _greedy_path(terms, out, size_dict, limit)
            self.last_search = SearchStats(
                backend="fallback_greedy",
                restarts=1,
                reconf_swaps=0,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=limit is not None,
            )
            return path
        path = ssa_to_linear(len(terms), ssa_path)
        limited = False

        if limit is not None:
            trimmed = _trim_to_memory_limit(terms, out, size_dict, ssa_path, limit)
            if trimmed != ssa_path:
                limited = True
                trimmed_lin = ssa_to_linear(len(terms), trimmed)
                greedy_lin = _greedy_path(terms, out, size_dict, limit)
                path = min(
                    trimmed_lin,
                    greedy_lin,
                    key=lambda p: _total_flops(terms, out, size_dict, p),
                )

        self.last_search = SearchStats(
            backend=stats.backend,
            restarts=stats.restarts,
            reconf_swaps=stats.reconf_swaps,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            memory_limited=limited,
            log10_flops=stats.log10_flops,
            log2_peak=stats.log2_peak,
            greedy_guard=stats.greedy_guard,
        )
        return path


def find_path(
    inputs: Sequence[Collection[Any]],
    output: Collection[Any],
    size_dict: Mapping[Any, int],
    *,
    mode: Mode = "1shot",
    variant: Variant = "compact",
    time_budget_ms: float | None = None,
    polish_k: int | None = None,
    memory_limit: int | None = None,
    seed: int = DEFAULT_SEED,
    backend: Backend = "auto",
    path_format: PathFormat = "linear",
    weights: Sequence[float] | None = None,
) -> Path:
    """Find a low-FLOPs tensor contraction path without requiring ``opt_einsum``.

    Parameters
    ----------
    inputs:
        Sequence of index collections, one per input tensor.
    output:
        Collection of output indices (empty for scalar contractions).
    size_dict:
        Mapping from each index label to its integer dimension.
    mode, variant, time_budget_ms, polish_k, memory_limit, seed, backend, weights:
        Passed through to :class:`Optimizer`.
    path_format:
        ``"linear"`` (default, compatible with ``opt_einsum`` / ``np.einsum`` / ``cotengra``)
        or ``"ssa"`` (static-single-assignment node IDs).

    The greedy guard and the greedy fallback (see :class:`Optimizer`) apply in both formats.
    """
    if path_format not in get_args(PathFormat):
        raise ValueError(f"path_format must be one of {get_args(PathFormat)}, got {path_format!r}")
    opt = Optimizer(
        mode=mode,
        variant=variant,
        time_budget_ms=time_budget_ms,
        polish_k=polish_k,
        seed=seed,
        backend=backend,
        weights=weights,
    )
    if path_format == "ssa":
        if memory_limit not in _UNLIMITED:
            raise ValueError("memory_limit is only supported when path_format='linear'")
        ssa, _ = opt.search_ssa(inputs, output, size_dict)
        return list(ssa)
    return opt(inputs, output, size_dict, memory_limit=memory_limit)


__all__ = [
    "DEFAULT_SEED",
    "Backend",
    "Mode",
    "Optimizer",
    "Path",
    "PathFormat",
    "SearchStats",
    "Variant",
    "find_path",
    "ssa_to_linear",
]
