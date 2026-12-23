"""Shared verification, statistics, and baseline runners for einpath benchmarks.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import einpath
from einpath.optimizer import ssa_to_linear


@dataclass(frozen=True)
class Network:
    """Immutable tensor-network benchmark instance."""

    graph_id: str
    family: str
    subfamily: str
    inputs: tuple[tuple[str, ...], ...]
    output: tuple[str, ...]
    size_dict: dict[str, int]

    @property
    def n_tensors(self) -> int:
        return len(self.inputs)

    @property
    def n_indices(self) -> int:
        return len(self.size_dict)


@dataclass(frozen=True)
class ExactVerification:
    """Arbitrary-precision big-integer contraction tree verification result."""

    valid: bool
    error: str | None
    total_flops: int
    peak_size: int
    log10_flops: float
    log2_peak: float


@dataclass(frozen=True)
class TreeDecompositionAudit:
    """Three-axiom tree-decomposition audit derived from a binary contraction tree."""

    valid_td: bool
    error: str | None
    treewidth: int
    max_bag_size: int
    n_bags: int


def linear_to_ssa(n_tensors: int, linear_path: Sequence[tuple[int, ...]]) -> list[tuple[int, int]]:
    """Convert an opt_einsum/cotengra linear pop-index path to binary SSA pairs."""
    active_ids = list(range(n_tensors))
    ssa: list[tuple[int, int]] = []
    for step, pair in enumerate(linear_path):
        if len(pair) != 2:
            raise ValueError(f"Expected binary contraction step, got {pair!r}")
        a, b = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
        vb = active_ids.pop(b)
        va = active_ids.pop(a)
        ssa.append((va, vb))
        active_ids.append(n_tensors + step)
    return ssa


def verify_contraction_path(
    net: Network,
    ssa_path: Sequence[tuple[int, int]],
) -> ExactVerification:
    """Independently verify an SSA contraction path using exact Python big integers."""
    n = net.n_tensors
    if len(ssa_path) != n - 1:
        return ExactVerification(False, f"expected {n - 1} steps, got {len(ssa_path)}", 0, 0, 0.0, 0.0)

    rem_count: Counter[str] = Counter()
    for legs in net.inputs:
        for ix in legs:
            rem_count[ix] += 1
    out_set = set(net.output)
    sd = net.size_dict

    def _prod(legs: frozenset[str] | set[str]) -> int:
        p = 1
        for ix in legs:
            p *= sd[ix]
        return p

    active: dict[int, frozenset[str]] = {i: frozenset(legs) for i, legs in enumerate(net.inputs)}
    peak_size = max((_prod(legs) for legs in active.values()), default=1)
    total_flops = 0

    for step, (u, v) in enumerate(ssa_path):
        if u == v or u not in active or v not in active:
            return ExactVerification(False, f"step {step}: invalid pair ({u}, {v})", 0, 0, 0.0, 0.0)
        lu = active.pop(u)
        lv = active.pop(v)
        involved = lu | lv
        total_flops += _prod(involved)

        res: set[str] = set()
        for ix in involved:
            cnt_uv = (1 if ix in lu else 0) + (1 if ix in lv else 0)
            keep = (ix in out_set) or (rem_count[ix] > cnt_uv)
            rem_count[ix] = rem_count[ix] - cnt_uv + (1 if keep else 0)
            if keep:
                res.add(ix)

        new_id = n + step
        active[new_id] = frozenset(res)
        sz = _prod(res)
        if sz > peak_size:
            peak_size = sz

    if len(active) != 1:
        return ExactVerification(False, f"expected 1 root, got {len(active)}", 0, 0, 0.0, 0.0)
    root_legs = next(iter(active.values()))
    if root_legs != out_set:
        return ExactVerification(
            False,
            f"output mismatch: got {sorted(root_legs)}, expected {sorted(out_set)}",
            total_flops,
            peak_size,
            math.log10(max(1, total_flops)),
            math.log2(max(1, peak_size)),
        )
    return ExactVerification(
        valid=True,
        error=None,
        total_flops=total_flops,
        peak_size=peak_size,
        log10_flops=math.log10(max(1, total_flops)),
        log2_peak=math.log2(max(1, peak_size)),
    )


def verify_tree_decomposition(
    net: Network,
    ssa_path: Sequence[tuple[int, int]],
) -> TreeDecompositionAudit:
    """Extract the canonical tree decomposition from an SSA tree and verify all 3 TD axioms."""
    n = net.n_tensors
    if len(ssa_path) != n - 1:
        return TreeDecompositionAudit(False, "bad_ssa_len", -1, 0, 0)

    rem_count: Counter[str] = Counter()
    for legs in net.inputs:
        for ix in legs:
            rem_count[ix] += 1
    out_set = set(net.output)

    active_legs: dict[int, frozenset[str]] = {i: frozenset(legs) for i, legs in enumerate(net.inputs)}
    bags: dict[int, frozenset[str]] = {i: frozenset(legs) for i, legs in enumerate(net.inputs)}
    tree_adj: dict[int, list[int]] = defaultdict(list)

    for step, (u, v) in enumerate(ssa_path):
        if u not in active_legs or v not in active_legs or u == v:
            return TreeDecompositionAudit(False, f"invalid_pair_step_{step}", -1, 0, 0)
        lu = active_legs.pop(u)
        lv = active_legs.pop(v)
        involved = lu | lv
        p = n + step
        bags[p] = involved
        tree_adj[p].append(u)
        tree_adj[u].append(p)
        tree_adj[p].append(v)
        tree_adj[v].append(p)

        res: set[str] = set()
        for ix in involved:
            cnt_uv = (1 if ix in lu else 0) + (1 if ix in lv else 0)
            keep = (ix in out_set) or (rem_count[ix] > cnt_uv)
            rem_count[ix] = rem_count[ix] - cnt_uv + (1 if keep else 0)
            if keep:
                res.add(ix)
        active_legs[p] = frozenset(res)

    all_ix = set(net.size_dict.keys())
    ix_to_nodes: dict[str, set[int]] = defaultdict(set)
    for nid, bag in bags.items():
        for ix in bag:
            ix_to_nodes[ix].add(nid)

    if set(ix_to_nodes.keys()) != all_ix:
        return TreeDecompositionAudit(False, "missing_vertex_coverage", -1, 0, len(bags))

    # Running intersection axiom: bags containing each index must form a connected subtree.
    for ix, nodes in ix_to_nodes.items():
        start = next(iter(nodes))
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in tree_adj[cur]:
                if nb in nodes and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) != len(nodes):
            return TreeDecompositionAudit(False, f"running_intersection_failed:{ix}", -1, 0, len(bags))

    max_bag = max((len(b) for b in bags.values()), default=0)
    return TreeDecompositionAudit(
        valid_td=True,
        error=None,
        treewidth=max(0, max_bag - 1),
        max_bag_size=max_bag,
        n_bags=len(bags),
    )


def to_single_char_einsum(
    net: Network,
) -> tuple[str, list[tuple[int, ...]], list[tuple[str, ...]], tuple[str, ...], dict[str, int]]:
    """Map arbitrary index labels to single-character Unicode symbols for opt_einsum / cotengra."""
    import opt_einsum as oe

    names = sorted(net.size_dict.keys())
    sym = {k: oe.get_symbol(i) for i, k in enumerate(names)}
    inp = [tuple(sym[k] for k in legs) for legs in net.inputs]
    out = tuple(sym[k] for k in net.output)
    sd = {sym[k]: int(net.size_dict[k]) for k in names}
    lhs = ",".join("".join(legs) for legs in inp)
    rhs = "".join(out)
    shapes = [tuple(int(net.size_dict[k]) for k in legs) for legs in net.inputs]
    return f"{lhs}->{rhs}", shapes, inp, out, sd


def verify_full(
    net: Network,
    ssa_path: Sequence[tuple[int, int]],
    *,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Verify SSA tree with Python big-int AND cotengra.ContractionTree (plus optional TD check)."""
    import cotengra as ctg

    ver = verify_contraction_path(net, ssa_path)
    if not ver.valid:
        raise RuntimeError(f"INVALID TREE on {net.graph_id}: {ver.error}")

    _, _, s_inp, s_out, s_sd = to_single_char_einsum(net)
    lin_path = ssa_to_linear(net.n_tensors, ssa_path)
    tr = ctg.ContractionTree.from_path(s_inp, s_out, s_sd, path=lin_path)
    if int(tr.total_flops()) != ver.total_flops:
        raise RuntimeError(
            f"cotengra FLOP parity mismatch on {net.graph_id}: ctg={tr.total_flops()} != py={ver.total_flops}"
        )
    max_leaf = max(
        (math.prod(net.size_dict[ix] for ix in legs) for legs in net.inputs),
        default=1,
    )
    ctg_peak = max(int(tr.max_size()), max_leaf)
    if ctg_peak != ver.peak_size:
        raise RuntimeError(
            f"cotengra peak parity mismatch on {net.graph_id}: ctg={ctg_peak} != py={ver.peak_size}"
        )

    rec: dict[str, Any] = {
        "graph_id": net.graph_id,
        "family": net.family,
        "subfamily": net.subfamily,
        "n_tensors": net.n_tensors,
        "n_indices": net.n_indices,
        "valid": True,
        "log10_flops": ver.log10_flops,
        "log2_peak": ver.log2_peak,
        "total_flops_str": str(ver.total_flops),
        "peak_size_str": str(ver.peak_size),
    }
    if check_td:
        td = verify_tree_decomposition(net, ssa_path)
        if not td.valid_td:
            raise RuntimeError(f"INVALID TREE DECOMPOSITION on {net.graph_id}: {td.error}")
        rec["treewidth_ub"] = td.treewidth
        rec["td_valid"] = True
    return rec, tr


def paired_bootstrap_ci(
    cand: Sequence[float],
    base: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261224,
) -> tuple[float, float, float, float]:
    """Return ``(mean_delta, ci_low, ci_high, p_value_2s)`` for paired ``cand - base``."""
    n = len(cand)
    if n != len(base) or n < 2:
        raise ValueError(f"Need >= 2 paired observations, got {n} vs {len(base)}")
    diffs = [float(c) - float(b) for c, b in zip(cand, base, strict=True)]
    mean_delta = sum(diffs) / n
    rng = random.Random(seed)
    inv_n = 1.0 / n
    boot = [sum(rng.choices(diffs, k=n)) * inv_n for _ in range(n_boot)]
    boot.sort()
    k_tail = max(0, min((n_boot - 1) // 2, math.floor((alpha / 2.0) * (n_boot + 1)) - 1))
    ci_low = boot[k_tail]
    ci_high = boot[n_boot - 1 - k_tail]
    non_pos = sum(1 for m in boot if m <= 0.0)
    non_neg = sum(1 for m in boot if m >= 0.0)
    p_2s = min(1.0, 2.0 * (min(non_pos, non_neg) + 1.0) / (n_boot + 1.0))
    return mean_delta, ci_low, ci_high, p_2s


def paired_compare(
    cand_rows: Sequence[dict[str, Any]],
    base_rows: Sequence[dict[str, Any]],
    *,
    metric_key: str = "log10_flops",
    peak_key: str = "log2_peak",
    seed: int = 20261224,
) -> dict[str, Any]:
    """Paired bootstrap comparison (positive ``mean_dlog10`` means candidate uses fewer FLOPs)."""
    c_neg = [-float(r[metric_key]) for r in cand_rows]
    b_neg = [-float(r[metric_key]) for r in base_rows]
    mean_df, lo_df, hi_df, p_f = paired_bootstrap_ci(c_neg, b_neg, seed=seed)

    c_pk = [float(r[peak_key]) for r in cand_rows]
    b_pk = [float(r[peak_key]) for r in base_rows]
    mean_dpk, lo_dpk, hi_dpk, p_pk = paired_bootstrap_ci(c_pk, b_pk, seed=seed + 1)

    diffs = [float(b[metric_key]) - float(c[metric_key]) for c, b in zip(cand_rows, base_rows, strict=True)]
    out: dict[str, Any] = {
        "n": len(cand_rows),
        "cand_mean_log10": sum(float(r[metric_key]) for r in cand_rows) / len(cand_rows),
        "base_mean_log10": sum(float(r[metric_key]) for r in base_rows) / len(base_rows),
        "mean_dlog10": mean_df,
        "geom_speedup": 10.0**mean_df,
        "ci95_dlog10": [lo_df, hi_df],
        "ci95_speedup": [10.0**lo_df, 10.0**hi_df],
        "p_2s_flops": p_f,
        "wins": sum(1 for d in diffs if d > 1e-6),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-6),
        "losses": sum(1 for d in diffs if d < -1e-6),
        "cand_mean_peak": sum(c_pk) / len(c_pk),
        "base_mean_peak": sum(b_pk) / len(b_pk),
        "mean_dpeak": mean_dpk,
        "ci95_dpeak": [lo_dpk, hi_dpk],
        "p_2s_peak": p_pk,
    }
    if "treewidth_ub" in cand_rows[0] and "treewidth_ub" in base_rows[0]:
        c_tw = [float(r["treewidth_ub"]) for r in cand_rows]
        b_tw = [float(r["treewidth_ub"]) for r in base_rows]
        mean_dtw, _, _, p_tw = paired_bootstrap_ci(c_tw, b_tw, seed=seed + 2)
        out["mean_dtw_ub"] = mean_dtw
        out["p_2s_tw_ub"] = p_tw
    if "wall_ms" in cand_rows[0] and "wall_ms" in base_rows[0]:
        out["cand_mean_ms"] = sum(float(r["wall_ms"]) for r in cand_rows) / len(cand_rows)
        out["base_mean_ms"] = sum(float(r["wall_ms"]) for r in base_rows) / len(base_rows)
    return out


def run_einpath_eval(
    net: Network,
    *,
    mode: str = "1shot",
    variant: str = "compact",
    time_budget_ms: float | None = None,
    polish_k: int | None = None,
    seed: int = 20261223,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Run ``einpath.Optimizer`` on one network and verify exact big-int + cotengra parity."""
    opt = einpath.Optimizer(
        mode=mode,  # type: ignore[arg-type]
        variant=variant,  # type: ignore[arg-type]
        time_budget_ms=time_budget_ms,
        polish_k=polish_k,
        seed=seed,
        backend="c",
    )
    t0 = time.perf_counter()
    ssa, stats = opt.search_ssa(net.inputs, net.output, net.size_dict)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    rec, tr = verify_full(net, ssa, check_td=check_td)
    if stats.log10_flops is not None and abs(rec["log10_flops"] - stats.log10_flops) > 1e-6:
        raise RuntimeError(
            f"C99 FLOP drift on {net.graph_id}: c={stats.log10_flops} vs py={rec['log10_flops']}"
        )
    rec.update(
        {
            "wall_ms": wall_ms,
            "restarts": stats.restarts,
            "reconf_swaps": stats.reconf_swaps,
        }
    )
    return rec, tr


def run_einpath_plus_k8(
    net: Network,
    *,
    mode: str = "1shot",
    variant: str = "compact",
    subtree_size: int = 8,
    seed: int = 20261223,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Run ``einpath`` initialization followed by ``cotengra`` subtree reconfiguration."""
    _, _, s_inp, s_out, s_sd = to_single_char_einsum(net)
    t0 = time.perf_counter()
    tree_r = einpath.cotengra_reconfigure(
        s_inp,
        s_out,
        s_sd,
        subtree_size=subtree_size,
        mode=mode,  # type: ignore[arg-type]
        variant=variant,  # type: ignore[arg-type]
        seed=seed,
        backend="c",
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ssa = linear_to_ssa(net.n_tensors, tree_r.get_path())
    rec, tr = verify_full(net, ssa, check_td=check_td)
    rec.update({"wall_ms": wall_ms, "restarts": 1})
    return rec, tr


def run_oe_eval(
    net: Network,
    *,
    optimize: str,
    max_time_s: float | None = None,
    max_repeats: int = 10_000,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Run ``opt_einsum`` (greedy, auto, or RandomGreedy) and verify the resulting tree."""
    import opt_einsum as oe

    eq, shapes, _, _, _ = to_single_char_einsum(net)
    t0 = time.perf_counter()
    if optimize == "rg_timed":
        opt = oe.RandomGreedy(max_repeats=max_repeats, max_time=max_time_s)
        lin_path, _ = oe.contract_path(eq, *shapes, shapes=True, optimize=opt)
        restarts = len(getattr(opt, "costs", [])) or 1
    else:
        lin_path, _ = oe.contract_path(eq, *shapes, shapes=True, optimize=optimize)
        restarts = 1
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ssa = linear_to_ssa(net.n_tensors, lin_path)
    rec, tr = verify_full(net, ssa, check_td=check_td)
    rec.update({"wall_ms": wall_ms, "restarts": restarts})
    return rec, tr


def run_ctg_eval(
    net: Network,
    *,
    methods: list[str],
    max_repeats: int,
    max_time_s: float | None = None,
    reconf_subtree_size: int | None = None,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Run ``cotengra.HyperOptimizer`` and verify the resulting tree."""
    import cotengra as ctg

    _, _, s_inp, s_out, s_sd = to_single_char_einsum(net)
    reconf_opts = {"subtree_size": reconf_subtree_size} if reconf_subtree_size else None
    t0 = time.perf_counter()
    opt = ctg.HyperOptimizer(
        methods=methods,
        max_repeats=max_repeats,
        max_time=max_time_s,
        reconf_opts=reconf_opts,
        parallel=False,
        progbar=False,
        on_trial_error="raise",
    )
    tr = opt.search(s_inp, s_out, s_sd)
    lin_path = tr.get_path()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ssa = linear_to_ssa(net.n_tensors, lin_path)
    rec, tr_ver = verify_full(net, ssa, check_td=check_td)
    restarts = len(getattr(opt, "scores", [])) or max_repeats
    rec.update({"wall_ms": wall_ms, "restarts": restarts})
    return rec, tr_ver


def run_minfill_eval(
    net: Network,
    *,
    k8_reconf: bool = False,
    check_td: bool = False,
) -> tuple[dict[str, Any], Any]:
    """Run classic MinFill primal elimination + bucket contraction (with optional cotengra k=8)."""
    t0 = time.perf_counter()
    names = sorted(net.size_dict.keys())
    idx_map = {name: i for i, name in enumerate(names)}
    out_ids = {idx_map[name] for name in net.output}
    m = len(names)
    log2_dims = [math.log2(float(net.size_dict[name])) for name in names]

    adj: list[set[int]] = [set() for _ in range(m)]
    for legs in net.inputs:
        ids = [idx_map[ix] for ix in legs]
        for i in range(len(ids)):
            u = ids[i]
            for j in range(i + 1, len(ids)):
                v = ids[j]
                adj[u].add(v)
                adj[v].add(u)

    alive = {i for i in range(m) if i not in out_ids}
    order: list[int] = []

    def _fill_count(v: int) -> int:
        nbrs = list(adj[v])
        d = len(nbrs)
        if d <= 1:
            return 0
        missing = 0
        for i in range(d):
            adj_ni = adj[nbrs[i]]
            for j in range(i + 1, d):
                if nbrs[j] not in adj_ni:
                    missing += 1
        return missing

    while alive:
        best_v = -1
        best_key = (10**18, 10**18, 10**18)
        for v in alive:
            deg = len(adj[v])
            fc = 0 if deg <= 1 else _fill_count(v)
            key = (fc, deg, v)
            if key < best_key:
                best_key = key
                best_v = v
                if fc == 0 and deg <= 1:
                    break
        order.append(best_v)
        nbrs = list(adj[best_v])
        alive.remove(best_v)
        for u in nbrs:
            adj[u].discard(best_v)
        for i in range(len(nbrs)):
            u = nbrs[i]
            for j in range(i + 1, len(nbrs)):
                w = nbrs[j]
                adj[u].add(w)
                adj[w].add(u)
        adj[best_v].clear()

    rem_cnt = [0] * m
    active_legs: dict[int, frozenset[int]] = {}
    idx_to_tens: list[set[int]] = [set() for _ in range(m)]
    for tid, legs in enumerate(net.inputs):
        f = frozenset(idx_map[ix] for ix in legs)
        active_legs[tid] = f
        for ix in f:
            rem_cnt[ix] += 1
            idx_to_tens[ix].add(tid)

    ssa_path: list[tuple[int, int]] = []
    next_id = net.n_tensors

    def _contract(u: int, v: int) -> int:
        nonlocal next_id
        lu = active_legs.pop(u)
        lv = active_legs.pop(v)
        for ix in lu:
            idx_to_tens[ix].discard(u)
        for ix in lv:
            idx_to_tens[ix].discard(v)
        involved = lu | lv
        res: set[int] = set()
        for ix in involved:
            cnt_uv = (1 if ix in lu else 0) + (1 if ix in lv else 0)
            keep = (ix in out_ids) or (rem_cnt[ix] > cnt_uv)
            rem_cnt[ix] = rem_cnt[ix] - cnt_uv + (1 if keep else 0)
            if keep:
                res.add(ix)
        pid = next_id
        next_id += 1
        rf = frozenset(res)
        active_legs[pid] = rf
        for ix in rf:
            idx_to_tens[ix].add(pid)
        ssa_path.append((u, v))
        return pid

    for v_idx in order:
        while len(idx_to_tens[v_idx]) >= 2:
            bucket = sorted(idx_to_tens[v_idx])
            best_pair = (bucket[0], bucket[1])
            best_key_f = (1e30, 1e30)
            for i in range(len(bucket)):
                u = bucket[i]
                lu = active_legs[u]
                for j in range(i + 1, len(bucket)):
                    w = bucket[j]
                    lw = active_legs[w]
                    uni = lu | lw
                    fl = sum(log2_dims[ix] for ix in uni)
                    out_sz = sum(
                        log2_dims[ix]
                        for ix in uni
                        if (ix in out_ids) or (rem_cnt[ix] > ((ix in lu) + (ix in lw)))
                    )
                    key_f = (fl, out_sz)
                    if key_f < best_key_f:
                        best_key_f = key_f
                        best_pair = (u, w)
            _contract(best_pair[0], best_pair[1])

    while len(active_legs) >= 2:
        ordered = sorted(
            active_legs.keys(),
            key=lambda t: (sum(log2_dims[ix] for ix in active_legs[t]), t),
        )
        _contract(ordered[0], ordered[1])

    init_ms = (time.perf_counter() - t0) * 1000.0
    if not k8_reconf:
        rec, tr = verify_full(net, ssa_path, check_td=check_td)
        rec.update({"wall_ms": init_ms, "restarts": 1})
        return rec, tr

    _, tr_init = verify_full(net, ssa_path, check_td=False)
    t1 = time.perf_counter()
    tr_r = tr_init.subtree_reconfigure(subtree_size=8)
    reconf_ms = (time.perf_counter() - t1) * 1000.0
    ssa_r = linear_to_ssa(net.n_tensors, tr_r.get_path())
    rec, tr = verify_full(net, ssa_r, check_td=check_td)
    rec.update({"wall_ms": init_ms + reconf_ms, "init_wall_ms": init_ms, "reconf_wall_ms": reconf_ms, "restarts": 1})
    return rec, tr


def run_slice_finder(
    tree: Any,
    *,
    target_size: int = 2**28,
    max_repeats: int = 16,
    temperature: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Run cotengra's standard SliceFinder identically on any verified ContractionTree."""
    import cotengra as ctg

    unsliced_flops = int(tree.total_flops())
    unsliced_peak = int(tree.max_size())
    t0 = time.perf_counter()
    if unsliced_peak <= target_size:
        return {
            "target_size": target_size,
            "target_log2": round(math.log2(target_size)),
            "unsliced_log10_flops": math.log10(max(1, unsliced_flops)),
            "unsliced_log2_peak": math.log2(max(1, unsliced_peak)),
            "sliced_log10_flops": math.log10(max(1, unsliced_flops)),
            "sliced_log2_peak": math.log2(max(1, unsliced_peak)),
            "nslices": 1,
            "n_sliced_inds": 0,
            "slice_overhead": 1.0,
            "slice_wall_ms": (time.perf_counter() - t0) * 1000.0,
            "constraint_met": True,
        }

    sf = ctg.SliceFinder(
        tree,
        target_size=target_size,
        temperature=temperature,
        minimize="flops",
        allow_outer=True,
        seed=seed,
    )
    ix_sl, _ = sf.search(max_repeats=max_repeats, target_size=target_size)
    tr_sl = tree.copy()
    for ix in ix_sl:
        tr_sl.remove_ind_(ix)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    sliced_flops = int(tr_sl.total_flops())
    sliced_peak = int(tr_sl.max_size())
    return {
        "target_size": target_size,
        "target_log2": round(math.log2(target_size)),
        "unsliced_log10_flops": math.log10(max(1, unsliced_flops)),
        "unsliced_log2_peak": math.log2(max(1, unsliced_peak)),
        "sliced_log10_flops": math.log10(max(1, sliced_flops)),
        "sliced_log2_peak": math.log2(max(1, sliced_peak)),
        "nslices": int(tr_sl.nslices),
        "n_sliced_inds": len(ix_sl),
        "slice_overhead": float(sliced_flops) / float(max(1, unsliced_flops)),
        "slice_wall_ms": wall_ms,
        "constraint_met": bool(sliced_peak <= target_size),
    }


def run_slice_and_reconf(
    tree: Any,
    *,
    target_size: int = 2**28,
    step_size: int = 4,
    max_repeats: int = 4,
    subtree_size: int = 8,
    maxiter: int = 64,
) -> dict[str, Any]:
    """Run cotengra's interleaved slice_and_reconfigure identically on any verified tree."""
    unsliced_flops = int(tree.total_flops())
    unsliced_peak = int(tree.max_size())
    t0 = time.perf_counter()
    if unsliced_peak <= target_size:
        return {
            "target_size": target_size,
            "target_log2": round(math.log2(target_size)),
            "unsliced_log10_flops": math.log10(max(1, unsliced_flops)),
            "unsliced_log2_peak": math.log2(max(1, unsliced_peak)),
            "sliced_log10_flops": math.log10(max(1, unsliced_flops)),
            "sliced_log2_peak": math.log2(max(1, unsliced_peak)),
            "nslices": 1,
            "n_sliced_inds": 0,
            "slice_overhead": 1.0,
            "slice_wall_ms": (time.perf_counter() - t0) * 1000.0,
            "constraint_met": True,
        }

    tr_sl = tree.slice_and_reconfigure(
        target_size=target_size,
        step_size=step_size,
        temperature=0.01,
        max_repeats=max_repeats,
        reconf_opts={"subtree_size": subtree_size, "maxiter": maxiter, "seed": 42},
        progbar=False,
        inplace=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    sliced_flops = int(tr_sl.total_flops())
    sliced_peak = int(tr_sl.max_size())
    return {
        "target_size": target_size,
        "target_log2": round(math.log2(target_size)),
        "unsliced_log10_flops": math.log10(max(1, unsliced_flops)),
        "unsliced_log2_peak": math.log2(max(1, unsliced_peak)),
        "sliced_log10_flops": math.log10(max(1, sliced_flops)),
        "sliced_log2_peak": math.log2(max(1, sliced_peak)),
        "nslices": int(tr_sl.nslices),
        "n_sliced_inds": len(tr_sl.sliced_inds),
        "slice_overhead": float(sliced_flops) / float(max(1, unsliced_flops)),
        "slice_wall_ms": wall_ms,
        "constraint_met": bool(sliced_peak <= target_size),
    }
