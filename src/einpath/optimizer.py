"""Drop-in tensor contraction path optimizer for opt_einsum and standalone use.

    import opt_einsum as oe
    import einpath

    out = oe.contract("ab,bc,cd->ad", x, y, z, optimize=einpath.Optimizer())

Also works standalone with zero external dependencies via ``einpath.find_path(...)``.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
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
    RULE_UNIFIED,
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
    import opt_einsum as _opt_einsum
    from opt_einsum.paths import PathOptimizer as _BaseOptimizer
except ImportError:  # pragma: no cover - verified explicitly in bare-import tests
    _opt_einsum = None

    class _BaseOptimizer:  # type: ignore[no-redef]
        """Minimal base when opt_einsum is not installed."""


Mode = Literal["1shot", "raw_1shot", "fast", "balanced"]
Variant = Literal["compact", "primary", "linear", "unified", "linear30"]
Backend = Literal["auto", "c", "python"]
PathFormat = Literal["linear", "ssa"]
Path = list[tuple[int, ...]]
Term = frozenset[Any]

DEFAULT_SEED = 20261223
_EXACT_TENSORS = 7
# v0.1.0 engine cap. Above it v0.1.0 returned opt_einsum's greedy path; v0.2 runs the engine there
# and also computes that greedy path, keeping whichever has fewer exact FLOPs ("greedy guard"), so
# large networks are never worse than under v0.1.0. Standard sizes are untouched (bit-exact).
LEGACY_ENGINE_CAP = 2048
_UNLIMITED: frozenset[Any] = frozenset({None, -1, math.inf})

_RULE_IDS: dict[str, int] = {
    "compact": RULE_COMPACT,
    "primary": RULE_PRIMARY,
    "linear": RULE_LINEAR,
    "unified": RULE_UNIFIED,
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
    active_ids = list(range(n_tensors))
    out: Path = []
    next_id = n_tensors
    for step in ssa_path:
        pos_map = {nid: i for i, nid in enumerate(active_ids)}
        positions = sorted(pos_map[nid] for nid in step)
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
    total = 0
    for step in path:
        picked = [remaining.pop(i) for i in sorted(step, reverse=True)]
        involved = frozenset[Any]().union(*picked)
        result = involved & out.union(*remaining)
        total += _step_flops(involved, bool(involved - result), len(picked), size_dict)
        remaining.append(result)
    return total


def _pure_greedy(
    terms: list[Term], out: Term, size_dict: Mapping[Any, int], limit: int | None
) -> Path:
    """Zero-dependency greedy fallback when opt_einsum is absent and limits are exceeded."""
    rem = list(terms)
    path: Path = []
    while len(rem) > 1:
        uses = Counter(ix for t in rem for ix in t)
        best_pair: tuple[int, int] | None = None
        best_key: tuple[int, int, int] | None = None
        n_rem = len(rem)
        for i in range(n_rem):
            ti = rem[i]
            sa = math.prod(int(size_dict[ix]) for ix in ti)
            for j in range(i + 1, n_rem):
                tj = rem[j]
                if not (ti & tj) and best_pair is not None:
                    continue
                involved = ti | tj
                res = frozenset(
                    ix for ix in involved if ix in out or uses[ix] > ((ix in ti) + (ix in tj))
                )
                s_out = math.prod(int(size_dict[ix]) for ix in res)
                if limit is not None and s_out > limit:
                    continue
                sb = math.prod(int(size_dict[ix]) for ix in tj)
                removed = s_out - (sa + sb)
                flops = math.prod(int(size_dict[ix]) for ix in involved)
                key = (0 if (ti & tj) else 1, removed, flops)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (i, j)
        if best_pair is None:
            path.append(tuple(range(len(rem))))
            break
        i, j = best_pair
        ti = rem[i]
        tj = rem[j]
        rem.pop(j)
        rem.pop(i)
        involved = ti | tj
        res = involved & out.union(*rem)
        rem.append(res)
        path.append((i, j))
    return path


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
        ``"compact"`` (default, 10-line nonlinear rule), ``"primary"``, ``"unified"`` (v0.2 rule
        with exact elimination / fill-in features), ``"linear"`` (24-feature linear control), or
        ``"linear30"`` (30-feature linear control).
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
        """Run the contraction engine and return ``(ssa_path, SearchStats)``."""
        t0 = time.perf_counter()
        terms = [frozenset(term) for term in inputs]
        out = frozenset(output)
        if not terms:
            raise ValueError("at least one input term is needed")
        unknown = out.difference(*terms)
        if unknown:
            raise ValueError(f"output indices {sorted(map(str, unknown))} appear in no input")
        n = len(terms)
        if n == 1:
            stats = SearchStats("python", 1, 0, (time.perf_counter() - t0) * 1000.0)
            self.last_search = stats
            return [], stats
        if n == 2:
            stats = SearchStats("python", 1, 0, (time.perf_counter() - t0) * 1000.0)
            self.last_search = stats
            return [(0, 1)], stats

        labels = _searched_labels(terms, size_dict)
        if n > MAX_TENSORS or len(labels) > MAX_INDICES:
            raise ValueError(
                f"{n} tensors with {len(labels)} indices exceed engine limits "
                f"({MAX_TENSORS} tensors, {MAX_INDICES} indices)"
            )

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
                flags=_flags,
            )
            stats = SearchStats(
                backend="c",
                restarts=int(res.restarts_run),
                reconf_swaps=int(res.reconf_swaps),
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=False,
                log10_flops=float(res.log10_flops),
                log2_peak=float(res.log2_peak),
            )
        else:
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
            stats = SearchStats(
                backend="python",
                restarts=res_py.restarts_run,
                reconf_swaps=res_py.reconf_swaps,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=False,
                log10_flops=res_py.log10_flops,
                log2_peak=res_py.log2_peak,
            )

        if (n > LEGACY_ENGINE_CAP or len(labels) > LEGACY_ENGINE_CAP) and _opt_einsum is not None:
            ssa, stats = self._greedy_guard(terms, out, size_dict, list(ssa), stats, t0)

        self.last_search = stats
        return ssa, stats

    def _greedy_guard(
        self,
        terms: list[Term],
        out: Term,
        size_dict: Mapping[Any, int],
        ssa: list[tuple[int, int]],
        stats: SearchStats,
        t0: float,
    ) -> tuple[list[tuple[int, int]], SearchStats]:
        """Above the v0.1.0 cap, keep the engine path unless opt_einsum greedy is strictly cheaper."""
        assert _opt_einsum is not None
        g_ssa = _linear_to_ssa(len(terms), _opt_einsum.paths.greedy(terms, out, dict(size_dict)))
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
        terms = [frozenset(term) for term in inputs]
        out = frozenset(output)
        if not terms:
            raise ValueError("at least one input term is needed")
        unknown = out.difference(*terms)
        if unknown:
            raise ValueError(f"output indices {sorted(map(str, unknown))} appear in no input")
        if len(terms) <= 2:
            path = [tuple(range(len(terms)))]
            self.last_search = SearchStats("c" if (self.backend != "python" and get_c_lib()) else "python", 1, 0, (time.perf_counter() - t0) * 1000.0)
            return path

        limit = None if memory_limit in _UNLIMITED else int(memory_limit)
        labels = _searched_labels(terms, size_dict)

        if len(terms) > MAX_TENSORS or len(labels) > MAX_INDICES:
            path, restarts = self._fallback_oversized(terms, out, size_dict, limit, len(labels))
            self.last_search = SearchStats(
                backend="fallback_greedy",
                restarts=restarts,
                reconf_swaps=0,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                memory_limited=limit is not None,
            )
            return path

        try:
            ssa_path, stats = self.search_ssa(terms, out, size_dict)
        except EngineCapacityError as exc:
            path, restarts = self._fallback_oversized(
                terms, out, size_dict, limit, len(labels), reason=str(exc)
            )
            self.last_search = SearchStats(
                backend="fallback_greedy",
                restarts=restarts,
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
                if _opt_einsum is not None:
                    greedy_lin = list(_opt_einsum.paths.greedy(terms, out, dict(size_dict), limit))
                else:
                    greedy_lin = _pure_greedy(terms, out, size_dict, limit)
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

    def _fallback_oversized(
        self,
        terms: list[Term],
        out: Term,
        size_dict: Mapping[Any, int],
        limit: int | None,
        n_labels: int,
        reason: str | None = None,
    ) -> tuple[Path, int]:
        detail = reason or (
            f"{len(terms)} tensors with {n_labels} indices exceed einpath's engine limits "
            f"({MAX_TENSORS} tensors, {MAX_INDICES} indices)"
        )
        warnings.warn(
            f"{detail}; falling back to greedy search",
            RuntimeWarning,
            stacklevel=3,
        )
        budget_ms = (
            self.time_budget_ms
            if self.time_budget_ms is not None
            else _MODES[self.mode].budget_ms
        )
        if _opt_einsum is not None:
            if budget_ms > 0.0 and limit is None:
                search = _opt_einsum.RandomGreedy(max_repeats=100_000, max_time=budget_ms / 1000.0)
                return list(search(terms, out, dict(size_dict))), len(search.costs)
            return list(_opt_einsum.paths.greedy(terms, out, dict(size_dict), limit)), 1
        return _pure_greedy(terms, out, size_dict, limit), 1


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
