"""Bit-exact parity tests: incremental C99 vs reference C99, and C99 vs pure-Python fallback.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import random

import pytest

from einpath import Optimizer, find_path
from einpath._engine import (
    FLAG_NO_INCREMENTAL,
    MODE_MULTISTART,
    MODE_SINGLE,
    RULE_COMPACT,
    RULE_LINEAR,
    RULE_PRIMARY,
    get_c_lib,
    run_c_engine,
)
from einpath._fallback import run_python_engine
from einpath._rules import LINEAR_CONTROL_WEIGHTS
from einpath.optimizer import _encode_csr, _searched_labels


def _gen_parity_graphs() -> list[tuple[str, list[tuple[str, ...]], tuple[str, ...], dict[str, int]]]:
    """Build diverse test graphs covering uniform d=2, heterogeneous dims, >64 indices, hyperedges, and disconnected graphs."""
    graphs: list[tuple[str, list[tuple[str, ...]], tuple[str, ...], dict[str, int]]] = []

    # 1. Uniform d=2 2D lattice with >64 indices (9x9 = 81 tensors, 144 indices)
    rows, cols = 9, 9
    legs: list[list[str]] = [[] for _ in range(rows * cols)]
    sd: dict[str, int] = {}
    ec = 0
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                ix = f"u{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + 1].append(ix)
                sd[ix] = 2
            if r + 1 < rows:
                ix = f"u{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + cols].append(ix)
                sd[ix] = 2
    graphs.append(("uniform_lat_9x9", [tuple(x) for x in legs], (), sd))

    # 2. Heterogeneous dims with open outputs & >64 indices (60 tensors, ~95 indices)
    rng = random.Random(101)
    n = 60
    legs = [[] for _ in range(n)]
    sd = {}
    ec = 0
    for i in range(1, n):
        p = rng.randrange(0, i)
        ix = f"h{ec}"
        ec += 1
        legs[i].append(ix)
        legs[p].append(ix)
        sd[ix] = rng.choice([2, 3, 5, 7, 11])
    for _ in range(40):
        u, v = rng.sample(range(n), 2)
        ix = f"h{ec}"
        ec += 1
        legs[u].append(ix)
        legs[v].append(ix)
        sd[ix] = rng.choice([2, 3, 5, 7])
    out = []
    for k in range(4):
        ox = f"out{k}"
        legs[k * 10].append(ox)
        sd[ox] = rng.choice([2, 3, 5])
        out.append(ox)
    graphs.append(("het_open_60", [tuple(x) for x in legs], tuple(out), sd))

    # 3. High-degree hypergraph (45 tensors, degree 3-5 hyperedges, mixed dims)
    rng = random.Random(202)
    n = 45
    legs = [[] for _ in range(n)]
    sd = {}
    for h in range(55):
        k = rng.choice([3, 4, 5])
        ix = f"hyp{h}"
        for u in rng.sample(range(n), k):
            legs[u].append(ix)
        sd[ix] = rng.choice([2, 2, 3])
    for u in range(n):
        if not legs[u]:
            ix = f"pad{u}"
            legs[u].append(ix)
            legs[(u + 1) % n].append(ix)
            sd[ix] = 2
    graphs.append(("hypergraph_45", [tuple(x) for x in legs], (), sd))

    # 4. Disconnected 3-component network (tests outer-product fallback path)
    disc_in = [
        ("a0", "a1"),
        ("a1", "a2"),
        ("a2", "a0"),
        ("b0", "b1", "b2"),
        ("b1", "b3"),
        ("b2", "b3"),
        ("c0", "c1"),
        ("c1", "c2"),
    ]
    disc_sd = {ix: 2 + (i % 3) for i, ix in enumerate(sorted({x for t in disc_in for x in t}))}
    graphs.append(("disconnected_3comp", disc_in, ("c0", "c2"), disc_sd))

    # 5. Small graph (6 tensors, triggers exact k=7 DP in default 1shot)
    small_in = [("i0", "i1"), ("i1", "i2"), ("i2", "i3"), ("i3", "i4"), ("i4", "i5"), ("i5", "i0", "i2")]
    small_sd = {"i0": 2, "i1": 3, "i2": 4, "i3": 2, "i4": 5, "i5": 3}
    graphs.append(("small_6", small_in, ("i0",), small_sd))

    return graphs


PARITY_GRAPHS = _gen_parity_graphs()


@pytest.mark.parametrize("variant", ["compact", "primary", "linear"])
@pytest.mark.parametrize("mode", ["raw_1shot", "1shot"])
@pytest.mark.parametrize("graph", PARITY_GRAPHS, ids=[g[0] for g in PARITY_GRAPHS])
def test_incremental_c99_matches_reference_c99_bit_exact(
    graph: tuple[str, list[tuple[str, ...]], tuple[str, ...], dict[str, int]],
    mode: str,
    variant: str,
) -> None:
    if get_c_lib() is None:
        pytest.skip("C99 backend not available")
    _, inputs, output, sd = graph
    opt = Optimizer(mode=mode, variant=variant, backend="c")  # type: ignore[arg-type]
    ssa_inc, st_inc = opt.search_ssa(inputs, output, sd, _flags=0)
    ssa_ref, st_ref = opt.search_ssa(inputs, output, sd, _flags=FLAG_NO_INCREMENTAL)
    assert ssa_inc == ssa_ref
    assert st_inc.log10_flops is not None and st_ref.log10_flops is not None
    assert abs(st_inc.log10_flops - st_ref.log10_flops) < 1e-12
    assert abs((st_inc.log2_peak or 0.0) - (st_ref.log2_peak or 0.0)) < 1e-12


@pytest.mark.parametrize("rule_id", [RULE_COMPACT, RULE_PRIMARY, RULE_LINEAR])
@pytest.mark.parametrize("graph", PARITY_GRAPHS[:4], ids=[g[0] for g in PARITY_GRAPHS[:4]])
def test_multistart_fixed_restarts_incremental_vs_reference_and_python(
    graph: tuple[str, list[tuple[str, ...]], tuple[str, ...], dict[str, int]],
    rule_id: int,
) -> None:
    """With fixed max_restarts and max_time_ms=0, Gumbel RNG draws must match bit-for-bit."""
    if get_c_lib() is None:
        pytest.skip("C99 backend not available")
    _, inputs, output, sd = graph
    terms = [frozenset(t) for t in inputs]
    out = frozenset(output)
    labels = _searched_labels(terms, sd)
    offsets, flat, idx_dim, idx_log2, idx_is_out = _encode_csr(terms, out, sd, labels)
    weights = LINEAR_CONTROL_WEIGHTS if rule_id == RULE_LINEAR else None

    ssa_inc, out_inc = run_c_engine(
        len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
        mode=MODE_MULTISTART, rule_id=rule_id, weights=weights,
        max_restarts=6, reconf_k=5, reconf_sweeps=2, max_time_ms=0.0, seed=12345, flags=0,
    )
    ssa_ref, out_ref = run_c_engine(
        len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
        mode=MODE_MULTISTART, rule_id=rule_id, weights=weights,
        max_restarts=6, reconf_k=5, reconf_sweeps=2, max_time_ms=0.0, seed=12345, flags=FLAG_NO_INCREMENTAL,
    )
    ssa_py, out_py = run_python_engine(
        len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
        mode=MODE_MULTISTART, rule_id=rule_id, weights=weights,
        max_restarts=6, reconf_k=5, reconf_sweeps=2, max_time_ms=0.0, seed=12345,
    )

    assert ssa_inc == ssa_ref == ssa_py
    assert abs(out_inc.log10_flops - out_ref.log10_flops) < 1e-12
    assert abs(out_inc.log10_flops - out_py.log10_flops) < 1e-12
    assert abs(out_inc.log2_peak - out_py.log2_peak) < 1e-12


@pytest.mark.parametrize("variant", ["compact", "primary", "linear"])
@pytest.mark.parametrize("mode", ["raw_1shot", "1shot"])
@pytest.mark.parametrize("graph", PARITY_GRAPHS, ids=[g[0] for g in PARITY_GRAPHS])
def test_c99_matches_pure_python_fallback_bit_exact(
    graph: tuple[str, list[tuple[str, ...]], tuple[str, ...], dict[str, int]],
    mode: str,
    variant: str,
) -> None:
    if get_c_lib() is None:
        pytest.skip("C99 backend not available")
    _, inputs, output, sd = graph
    opt_c = Optimizer(mode=mode, variant=variant, backend="c")  # type: ignore[arg-type]
    opt_py = Optimizer(mode=mode, variant=variant, backend="python")  # type: ignore[arg-type]
    ssa_c, st_c = opt_c.search_ssa(inputs, output, sd)
    ssa_py, st_py = opt_py.search_ssa(inputs, output, sd)
    assert ssa_c == ssa_py
    assert st_c.backend == "c"
    assert st_py.backend == "python"
    assert abs((st_c.log10_flops or 0.0) - (st_py.log10_flops or 0.0)) < 1e-12
    assert abs((st_c.log2_peak or 0.0) - (st_py.log2_peak or 0.0)) < 1e-12


def test_incremental_cache_skips_clean_pairs() -> None:
    if get_c_lib() is None:
        pytest.skip("C99 backend not available")
    _, inputs, output, sd = PARITY_GRAPHS[0]  # 81-tensor 9x9 lattice
    terms = [frozenset(t) for t in inputs]
    out = frozenset(output)
    labels = _searched_labels(terms, sd)
    offsets, flat, idx_dim, idx_log2, idx_is_out = _encode_csr(terms, out, sd, labels)

    _, out_inc = run_c_engine(
        len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
        mode=MODE_SINGLE, rule_id=RULE_COMPACT, max_restarts=1, reconf_k=0, flags=0,
    )
    _, out_ref = run_c_engine(
        len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
        mode=MODE_SINGLE, rule_id=RULE_COMPACT, max_restarts=1, reconf_k=0, flags=FLAG_NO_INCREMENTAL,
    )
    assert out_inc.pairs_scored == out_ref.pairs_scored
    assert out_inc.pairs_recomputed < out_ref.pairs_recomputed // 4


def test_pure_python_backend_end_to_end_find_path() -> None:
    _, inputs, output, sd = PARITY_GRAPHS[4]  # small_6
    path = find_path(inputs, output, sd, mode="1shot", backend="python")
    assert len(path) == len(inputs) - 1
    assert all(len(step) == 2 for step in path)
    # Also test timed mode on pure-Python backend
    opt_py = Optimizer(mode="fast", time_budget_ms=15.0, backend="python")
    path_fast = opt_py(inputs, output, sd)
    assert len(path_fast) == len(inputs) - 1
    assert opt_py.last_search is not None and opt_py.last_search.backend == "python"
    assert math.isfinite(opt_py.last_search.log10_flops or 0.0)
