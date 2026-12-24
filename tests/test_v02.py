"""einpath v0.2 tests: lifted engine limits, input validation, greedy guard, the linear30 rule.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import ctypes
import random
import warnings

import pytest

from einpath import Optimizer
from einpath import find_path as einpath_find_path
from einpath._engine import (
    ABI_VERSION,
    FLAG_NO_INCREMENTAL,
    MAX_INDICES,
    MAX_TENSORS,
    MODE_MULTISTART,
    MODE_SINGLE,
    RULE_LINEAR,
    RULE_LINEAR_X,
    engine_limits,
    get_c_lib,
    run_c_engine,
)
from einpath._fallback import run_python_engine
from einpath._rules import LINEAR_CONTROL_WEIGHTS, LINEAR_X_CONTROL_WEIGHTS, NUM_FEATURES
from einpath.optimizer import LEGACY_ENGINE_CAP, _encode_csr, _searched_labels, _ssa_exact_cost

needs_c = pytest.mark.skipif(get_c_lib() is None, reason="C99 backend not available")


def _lattice(rows: int, cols: int, dim: int = 2) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    legs: list[list[str]] = [[] for _ in range(rows * cols)]
    sd: dict[str, int] = {}
    k = 0
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < rows and cc < cols:
                    ix = f"b{k}"
                    k += 1
                    legs[u].append(ix)
                    legs[rr * cols + cc].append(ix)
                    sd[ix] = dim
    return [tuple(x) for x in legs], sd


def _random_tree_network(n: int, seed: int) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    rng = random.Random(seed)
    legs: list[list[str]] = [[] for _ in range(n)]
    sd: dict[str, int] = {}
    for i in range(1, n):
        p = rng.randrange(0, i)
        ix = f"t{i}"
        legs[i].append(ix)
        legs[p].append(ix)
        sd[ix] = rng.choice((2, 3, 4))
    return [tuple(x) for x in legs], sd


def _encode(inputs, output, sd):
    terms = [frozenset(t) for t in inputs]
    labels = _searched_labels(terms, sd)
    return terms, labels, _encode_csr(terms, frozenset(output), sd, labels)


# ---------------------------------------------------------------------------------------------
# Limits / ABI / validation
# ---------------------------------------------------------------------------------------------


@needs_c
def test_engine_limits_and_abi() -> None:
    assert ABI_VERSION == 3
    assert engine_limits() == (MAX_TENSORS, MAX_INDICES)
    lib = get_c_lib()
    mt, mi, nf = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
    lib.einpath_limits(ctypes.byref(mt), ctypes.byref(mi), ctypes.byref(nf))
    assert (mt.value, mi.value, nf.value) == (MAX_TENSORS, MAX_INDICES, NUM_FEATURES) == (16384, 32768, 30)
    assert MAX_TENSORS >= 8192 and MAX_INDICES >= 8192
    assert LEGACY_ENGINE_CAP == 2048


@needs_c
def test_c_engine_runs_far_beyond_the_v010_cap_without_warning() -> None:
    # 9,000 tensors / 8,999 indices: beyond the 8,192 target, previously a greedy fallback.
    inputs, sd = _random_tree_network(9000, seed=5)
    opt = Optimizer("raw_1shot", backend="c")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ssa, stats = opt.search_ssa(inputs, (), sd)
    assert stats.backend == "c"
    assert len(ssa) == len(inputs) - 1
    terms = [frozenset(t) for t in inputs]
    flops, _ = _ssa_exact_cost(terms, frozenset(), sd, ssa)
    assert flops > 0


@needs_c
@pytest.mark.parametrize("bad", ["index_out_of_range", "negative_index", "non_monotone_ptr", "nan_dim"])
def test_bad_input_is_rejected_not_truncated(bad: str) -> None:
    inputs, sd = _random_tree_network(12, seed=1)
    terms, labels, (offsets, flat, idx_dim, idx_log2, idx_is_out) = _encode(inputs, (), sd)
    offsets, flat, idx_log2 = list(offsets), list(flat), list(idx_log2)
    if bad == "index_out_of_range":
        flat[3] = len(labels) + 5
    elif bad == "negative_index":
        flat[2] = -1
    elif bad == "non_monotone_ptr":
        offsets[4], offsets[5] = offsets[5], offsets[4]
    else:
        idx_log2[0] = float("nan")
    with pytest.raises(RuntimeError, match="malformed_graph_input"):
        run_c_engine(
            len(terms), len(labels), offsets, flat, idx_dim, idx_log2, idx_is_out,
            mode=MODE_SINGLE, rule_id=0, weights=None, max_restarts=1, reconf_k=0,
            reconf_sweeps=0, max_time_ms=0.0, seed=1, flags=0,
        )


def test_search_ssa_falls_back_beyond_limits_like_call() -> None:
    half = MAX_INDICES // 2 + 20
    inputs = [(*(f"a{i}" for i in range(half)), "x"), (*(f"b{i}" for i in range(half)), "x"), ("x",)]
    sd = {ix: 2 for t in inputs for ix in t}
    opt = Optimizer("1shot")
    with pytest.warns(RuntimeWarning, match="exceed einpath's engine limits"):
        ssa, stats = opt.search_ssa(inputs, (), sd)
    assert stats.backend == "fallback_greedy" and opt.last_search is stats
    assert sorted(x for step in ssa for x in step) == list(range(2 * len(inputs) - 2))


# ---------------------------------------------------------------------------------------------
# Greedy guard above the legacy cap
# ---------------------------------------------------------------------------------------------


@needs_c
def test_greedy_guard_never_worse_than_greedy_above_legacy_cap() -> None:
    oe = pytest.importorskip("opt_einsum")
    from einpath.optimizer import _linear_to_ssa

    inputs, sd = _lattice(46, 46)  # 2,116 tensors, 4,140 indices
    terms = [frozenset(t) for t in inputs]
    opt = Optimizer("1shot", backend="c")
    ssa, stats = opt.search_ssa(inputs, (), sd)
    greedy = _linear_to_ssa(len(terms), oe.paths.greedy(terms, frozenset(), dict(sd)))
    assert _ssa_exact_cost(terms, frozenset(), sd, ssa) <= _ssa_exact_cost(terms, frozenset(), sd, greedy)
    assert isinstance(stats.greedy_guard, bool)


@needs_c
def test_greedy_guard_not_applied_at_standard_sizes() -> None:
    inputs, sd = _lattice(20, 20)
    _, st = Optimizer("1shot", backend="c").search_ssa(inputs, (), sd)
    assert st.greedy_guard is False


# ---------------------------------------------------------------------------------------------
# linear30 (opt-in, experimental 30-feature linear rule)
# ---------------------------------------------------------------------------------------------


def _parity_cases():
    cases = []
    inputs, sd = _lattice(7, 8, dim=2)
    cases.append(("lattice_d2", inputs, (), sd))
    rng = random.Random(11)
    n = 70
    legs: list[list[str]] = [[] for _ in range(n)]
    sd2: dict[str, int] = {}
    for h in range(90):
        ix = f"h{h}"
        sd2[ix] = 2
        for u in rng.sample(range(n), rng.choice((2, 3, 4))):
            legs[u].append(ix)
    for u in range(n):
        if not legs[u]:
            legs[u].append(f"h{u % 90}")
    cases.append(("hyper_d2", [tuple(x) for x in legs], (), sd2))
    inputs3, sd3 = _random_tree_network(60, seed=3)
    for k in range(25):
        a, b = rng.sample(range(60), 2)
        ix = f"loop{k}"
        inputs3[a] = (*inputs3[a], ix)
        inputs3[b] = (*inputs3[b], ix)
        sd3[ix] = rng.choice((2, 3, 5))
    cases.append(("hetero_loops", inputs3, ("t5",), sd3))
    # Stress cases for the bit-exact fast paths (word-occupancy lookahead, cached clique weights,
    # smaller-side fill-in count): dangling legs, hyperedges of degree 3-6, open output legs, and
    # a layered circuit whose contraction frontier spans several 64-bit words.
    for name, dims in (("stress_all2", (2,)), ("stress_mixed", (2, 3, 4, 5))):
        r = random.Random(len(name))
        n4 = 64
        lg: list[list[str]] = [[] for _ in range(n4)]
        sd4: dict[str, int] = {}
        out4: list[str] = []
        for i in range(1, n4):
            ix = f"s{i}"
            lg[i].append(ix)
            lg[r.randrange(i)].append(ix)
            sd4[ix] = r.choice(dims)
        for k in range(150):
            u = r.random()
            if u < 0.10:
                holders = [r.randrange(n4)]
            elif u < 0.75:
                holders = r.sample(range(n4), 2)
            else:
                holders = r.sample(range(n4), r.randint(3, 6))
            ix = f"x{k}"
            for h in holders:
                lg[h].append(ix)
            sd4[ix] = r.choice(dims)
            if r.random() < 0.05:
                out4.append(ix)
        cases.append((name, [tuple(x) for x in lg], tuple(out4), sd4))
    q, layers = 9, 8
    lg2: list[list[str]] = [[] for _ in range(q * layers)]
    sd5: dict[str, int] = {}
    for t in range(layers):
        for i in range(q):
            node = t * q + i
            if t + 1 < layers:
                ix = f"w{t}_{i}"
                lg2[node].append(ix)
                lg2[node + q].append(ix)
                sd5[ix] = 2
            j = (i + 1 + (t % 2)) % q
            if (i + t) % 2 == 0 and j != i:
                ix = f"c{t}_{i}"
                lg2[node].append(ix)
                lg2[t * q + j].append(ix)
                sd5[ix] = 2
    cases.append(("layered_circuit", [tuple(x) for x in lg2], (), sd5))
    return cases


PARITY = _parity_cases()


def _w30(seed: int) -> list[float]:
    rng = random.Random(seed)
    return list(LINEAR_CONTROL_WEIGHTS) + [rng.uniform(-0.6, 0.6) for _ in range(6)]


@needs_c
@pytest.mark.parametrize("case", PARITY, ids=[c[0] for c in PARITY])
@pytest.mark.parametrize("rule", ["linear30_default", "linear30_random"])
@pytest.mark.parametrize("mode", ["single_raw", "single_k5", "multistart"])
def test_new_rules_c_python_and_incremental_parity(case, rule: str, mode: str) -> None:
    _, inputs, output, sd = case
    terms, labels, enc = _encode(inputs, output, sd)
    rule_id = RULE_LINEAR_X
    weights = list(LINEAR_X_CONTROL_WEIGHTS) if rule == "linear30_default" else _w30(7)
    cfg = {
        "single_raw": dict(mode=MODE_SINGLE, max_restarts=1, reconf_k=0, reconf_sweeps=0),
        "single_k5": dict(mode=MODE_SINGLE, max_restarts=1, reconf_k=5, reconf_sweeps=2),
        "multistart": dict(mode=MODE_MULTISTART, max_restarts=6, reconf_k=5, reconf_sweeps=2),
    }[mode]
    args = (len(terms), len(labels), *enc)
    ssa_c, out_c = run_c_engine(*args, rule_id=rule_id, weights=weights, max_time_ms=0.0, seed=99, flags=0, **cfg)
    ssa_r, out_r = run_c_engine(*args, rule_id=rule_id, weights=weights, max_time_ms=0.0, seed=99,
                                flags=FLAG_NO_INCREMENTAL, **cfg)
    ssa_p, out_p = run_python_engine(*args, rule_id=rule_id, weights=weights, max_time_ms=0.0, seed=99, **cfg)
    assert ssa_c == ssa_r == [tuple(x) for x in ssa_p]
    assert out_c.log10_flops == out_r.log10_flops == out_p.log10_flops
    assert out_c.log2_peak == out_p.log2_peak
    assert (out_c.pairs_scored, out_c.pairs_recomputed) == (out_p.pairs_scored, out_p.pairs_recomputed)


@needs_c
@pytest.mark.parametrize("case", PARITY, ids=[c[0] for c in PARITY])
def test_linear30_with_zero_extended_weights_equals_linear24(case) -> None:
    _, inputs, output, sd = case
    terms, labels, enc = _encode(inputs, output, sd)
    args = (len(terms), len(labels), *enc)
    kw = dict(mode=MODE_SINGLE, max_restarts=1, reconf_k=5, reconf_sweeps=2, max_time_ms=0.0, seed=3, flags=0)
    ssa24, o24 = run_c_engine(*args, rule_id=RULE_LINEAR, weights=list(LINEAR_CONTROL_WEIGHTS), **kw)
    ssa30, o30 = run_c_engine(*args, rule_id=RULE_LINEAR_X, weights=list(LINEAR_CONTROL_WEIGHTS) + [0.0] * 6, **kw)
    assert ssa24 == ssa30
    assert o24.log10_flops == o30.log10_flops


@pytest.mark.parametrize("variant", ["linear30"])
def test_new_variants_end_to_end(variant: str) -> None:
    inputs, sd = _lattice(5, 6, dim=3)
    for backend in (["c", "python"] if get_c_lib() is not None else ["python"]):
        opt = Optimizer("1shot", variant=variant, backend=backend)  # type: ignore[arg-type]
        path = opt([set(t) for t in inputs], set(), sd)
        assert len(path) == len(inputs) - 1


def test_weight_count_validation_per_variant() -> None:
    with pytest.raises(ValueError, match="length 30"):
        Optimizer(variant="linear30", weights=[0.0] * 24)
    with pytest.raises(ValueError, match="length 24"):
        Optimizer(variant="linear", weights=[0.0] * 30)
    with pytest.raises(ValueError, match="only be supplied"):
        Optimizer(variant="compact", weights=[0.0] * 30)


def test_unified_variant_is_not_shipped() -> None:
    with pytest.raises(ValueError, match=r"variant must be one of \('compact', 'primary', 'linear', 'linear30'\)"):
        Optimizer(variant="unified")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="variant must be one of"):
        einpath_find_path(["ab", "bc", "cd"], "ad", dict.fromkeys("abcd", 2), variant="unified")  # type: ignore[arg-type]
    inputs, sd = _lattice(3, 3)
    terms, labels, enc = _encode(inputs, (), sd)
    args = (len(terms), len(labels), *enc)
    kw = dict(mode=MODE_SINGLE, max_restarts=1, reconf_k=0, reconf_sweeps=0, max_time_ms=0.0, seed=1)
    with pytest.raises(ValueError, match="unknown rule id 3"):
        run_python_engine(*args, rule_id=3, **kw)
    if get_c_lib() is not None:
        with pytest.raises(RuntimeError, match="invalid_scoring_rule"):
            run_c_engine(*args, rule_id=3, flags=0, **kw)
