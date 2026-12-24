"""Work guard, greedy guard and fallback contract tests.

The contract: every public entry point (``Optimizer``, ``find_path`` in both formats and the
``cotengra`` bridge) plans through one shared function, and the greedy path used by the guard and
by every fallback is einpath's built-in copy of opt_einsum's greedy, so results are the same with
or without opt_einsum installed.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

import einpath._engine as engine
from einpath import Optimizer, find_path
from einpath._engine import (
    FLAG_GUARD_ONLY,
    MAX_INDICES,
    MAX_TENSORS,
    MAX_WORK_ESTIMATE,
    MODE_SINGLE,
    RULE_COMPACT,
    RULE_LINEAR_X,
    EngineCapacityError,
    get_c_lib,
    run_c_engine,
)
from einpath._fallback import _PrecompGraph, guard_work_estimate, run_python_engine
from einpath._rules import LINEAR_X_CONTROL_WEIGHTS
from einpath.optimizer import (
    _branch_greedy_ssa,
    _encode_csr,
    _greedy_ssa,
    _int_sizes,
    _searched_labels,
    ssa_to_linear,
)

needs_c = pytest.mark.skipif(get_c_lib() is None, reason="C99 backend not available")
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------------------------


def _shape(family: str, k: int) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    """Adversarial shapes for the work guard (every dimension 2)."""
    if family == "hyper":  # k tensors share index h; one extra tensor keeps h off some tensor
        inputs = [("h", f"o{i}") for i in range(k)] + [("z",)]
    elif family == "hyperchain":  # one dense hyperedge plus a chain through every tensor
        inputs = [("h", f"c{i}", f"c{i + 1}") for i in range(k)] + [("z",)]
    elif family == "star":  # a hub tensor bonded to k leaves, each leaf with an open leg
        inputs = [tuple(f"b{i}" for i in range(k))] + [(f"b{i}", f"o{i}") for i in range(k)]
    elif family == "disc":  # k tensors that share nothing
        inputs = [(f"o{i}",) for i in range(k)]
    else:
        raise ValueError(family)
    sd = {ix: 2 for t in inputs for ix in t}
    return inputs, sd


def _open_legs(terms: list[frozenset]) -> frozenset:
    seen: dict = {}
    for t in terms:
        for ix in t:
            seen[ix] = seen.get(ix, 0) + 1
    return frozenset(ix for ix, c in seen.items() if c == 1)


def _lattice(rows: int, cols: int, dim: int = 2, torus: bool = False) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    legs: list[list[str]] = [[] for _ in range(rows * cols)]
    sd: dict[str, int] = {}
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for name, rr, cc in ((f"h{r}_{c}", r, c + 1), (f"v{r}_{c}", r + 1, c)):
                if torus:
                    rr, cc = rr % rows, cc % cols
                elif rr >= rows or cc >= cols:
                    continue
                legs[u].append(name)
                legs[rr * cols + cc].append(name)
                sd[name] = dim
    return [tuple(x) for x in legs], sd


def _tree(n: int, seed: int) -> tuple[list[tuple[str, ...]], dict[str, int]]:
    rng = random.Random(seed)
    legs: list[list[str]] = [[] for _ in range(n)]
    sd: dict[str, int] = {}
    for i in range(1, n):
        ix = f"t{i}"
        legs[i].append(ix)
        legs[rng.randrange(i)].append(ix)
        sd[ix] = rng.choice((2, 3, 4))
    return [tuple(x) for x in legs], sd


def _random_network(rng: random.Random) -> tuple[list[frozenset], frozenset, dict[str, int]]:
    n = rng.choice((3, 5, 8, 13, 21, 34, 55))
    sizes: dict[str, int] = {}
    legs: list[set[str]] = [set() for _ in range(n)]
    for k in range(rng.randint(n // 2, 2 * n)):
        ix = f"i{k}"
        sizes[ix] = rng.choice((1, 2, 2, 3, 4))
        for u in rng.sample(range(n), rng.randint(1, min(n, 5))):
            legs[u].add(ix)
    if rng.random() < 0.3:
        sizes["batch"] = 3
        for leg in legs:
            leg.add("batch")
    for u in range(n):
        if not legs[u]:
            legs[u].add(f"open{u}")
            sizes[f"open{u}"] = 2
    if rng.random() < 0.3:
        legs[rng.randrange(n)] = set(legs[rng.randrange(n)])  # duplicate input
    terms = [frozenset(x) for x in legs]
    out = frozenset(ix for ix in _open_legs(terms) if rng.random() < 0.5)
    return terms, out, sizes


def _encoded(inputs, output, sd):
    terms = [frozenset(t) for t in inputs]
    labels = _searched_labels(terms, sd)
    return len(terms), len(labels), _encode_csr(terms, frozenset(output), sd, labels)


def _c_guard_rejects(inputs, output, sd) -> bool:
    n, m, enc = _encoded(inputs, output, sd)
    try:
        run_c_engine(n, m, *enc, mode=MODE_SINGLE, rule_id=RULE_COMPACT, flags=FLAG_GUARD_ONLY)
    except EngineCapacityError as exc:
        assert "graph_exceeds_engine_work_limit" in str(exc)
        return True
    return False


def _python_guard_rejects(inputs, output, sd) -> bool:
    n, m, (offsets, flat, _dims, log2, is_out) = _encoded(inputs, output, sd)
    try:
        _PrecompGraph(n, m, offsets, flat, log2, is_out)
    except EngineCapacityError as exc:
        assert "graph_exceeds_engine_work_limit" in str(exc)
        return True
    return False


# ---------------------------------------------------------------------------------------------
# Built-in greedy is opt_einsum's greedy
# ---------------------------------------------------------------------------------------------


def test_builtin_greedy_matches_opt_einsum_on_random_networks() -> None:
    oe = pytest.importorskip("opt_einsum")
    rng = random.Random(2026)
    limited = 0
    for _ in range(250):
        terms, out, sizes = _random_network(rng)
        ints = _int_sizes(terms, sizes)
        n = len(terms)
        assert ssa_to_linear(n, _greedy_ssa(terms, out, ints)) == [tuple(s) for s in oe.paths.greedy(terms, out, dict(sizes))]
        peak = max(math.prod(sizes[ix] for ix in t) for t in terms)
        for limit in (peak, 4 * peak, 32 * peak):
            ref = [tuple(s) for s in oe.paths.greedy(terms, out, dict(sizes), limit)]
            assert ssa_to_linear(n, _branch_greedy_ssa(terms, out, ints, limit)) == ref
            limited += 1
    assert limited == 750


def test_builtin_greedy_matches_opt_einsum_on_a_large_lattice() -> None:
    oe = pytest.importorskip("opt_einsum")
    inputs, sd = _lattice(46, 46)  # 2,116 tensors: above the v0.1.0 cap, where the guard runs
    terms = [frozenset(t) for t in inputs]
    mine = ssa_to_linear(len(terms), _greedy_ssa(terms, frozenset(), _int_sizes(terms, sd)))
    assert mine == [tuple(s) for s in oe.paths.greedy(terms, frozenset(), dict(sd))]


def test_memory_limited_greedy_has_no_recursion_limit() -> None:
    # opt_einsum's memory-limited greedy recurses once per contraction and fails above about
    # 1,000 tensors; above 512 tensors einpath trims the plain greedy path instead.
    inputs, sd = _tree(1500, seed=9)
    terms = [frozenset(t) for t in inputs]
    opt = Optimizer("raw_1shot")
    path = opt(terms, frozenset(), sd, memory_limit=64)
    assert sum(len(step) - 1 for step in path) == len(terms) - 1


# ---------------------------------------------------------------------------------------------
# Work guard: same ceilings and integers in both engines
# ---------------------------------------------------------------------------------------------


def test_guard_work_estimate_by_hand() -> None:
    # path 0-1-2 plus three isolated tensors: degrees 1, 2, 1, 0, 0, 0 and four pieces
    nbrs = [[1], [0, 2], [1], [], [], []]
    look, pairs, pieces = 1 + 8 + 1, 2, 4
    outer = math.comb(pieces, 3) * (8 * 1 + 2 * 1 + 64)
    assert guard_work_estimate(6, 6, nbrs) == look + 6 * pairs + outer == 318


@pytest.mark.parametrize(
    "family,k,step",
    [("hyper", 16383, "pair incidence"), ("hyper", 2000, "adjacent pairs"), ("hyperchain", 2000, "adjacent pairs"),
     ("star", 2000, "work estimate"), ("disc", 2000, "work estimate"), ("disc", 16384, "work estimate")],
)
def test_dense_shapes_are_rejected_quickly_by_both_engines(family: str, k: int, step: str) -> None:
    inputs, sd = _shape(family, k)
    n, m, enc = _encoded(inputs, (), sd)
    kw = dict(mode=MODE_SINGLE, rule_id=RULE_LINEAR_X, weights=list(LINEAR_X_CONTROL_WEIGHTS), max_restarts=1,
              reconf_k=5, reconf_sweeps=2, max_time_ms=0.0, seed=1)
    if get_c_lib() is not None:
        t0 = time.perf_counter()
        with pytest.raises(EngineCapacityError, match="graph_exceeds_engine_work_limit"):
            run_c_engine(n, m, *enc, flags=0, **kw)
        assert time.perf_counter() - t0 < 1.0
    t0 = time.perf_counter()
    with pytest.raises(EngineCapacityError, match="graph_exceeds_engine_work_limit"):
        run_python_engine(n, m, *enc, **kw)
    assert time.perf_counter() - t0 < 15.0, step


def _hyper_work(k: int) -> int:  # k-clique plus one isolated tensor; m = k + 2 indices
    nw = (k + 2 + 63) // 64
    return k * (k - 1) ** 3 * max(1, nw // 8) + (k + 1) * math.comb(k, 2)


def _star_work(k: int) -> int:  # hub of degree k, k leaves of degree 1; m = 2k indices
    nw = (2 * k + 63) // 64
    return (k**3 + k) * max(1, nw // 8) + (k + 1) * k


def _disc_work(k: int) -> int:  # k isolated tensors; m = k indices
    w = (k + 63) // 64
    return math.comb(k, 3) * (8 * w + 2 * w + 64)


@needs_c
@pytest.mark.parametrize("family,work", [("hyper", _hyper_work), ("star", _star_work), ("disc", _disc_work)])
def test_both_engines_flip_at_the_same_graph_size(family: str, work) -> None:
    k = 3
    while work(k) <= MAX_WORK_ESTIMATE:
        k += 1
    for size, rejected in ((k - 1, False), (k, True)):
        inputs, sd = _shape(family, size)
        assert _c_guard_rejects(inputs, (), sd) is rejected, (family, size)
        assert _python_guard_rejects(inputs, (), sd) is rejected, (family, size)


@needs_c
def test_benchmark_shaped_networks_pass_the_guard() -> None:
    for inputs, sd in (_lattice(46, 46), _lattice(128, 128, torus=True), _tree(16384, seed=3), _shape("star", 900)):
        assert not _c_guard_rejects(inputs, (), sd)
    for inputs, sd in (_lattice(46, 46), _tree(3000, seed=4)):
        assert not _python_guard_rejects(inputs, (), sd)


@pytest.mark.parametrize("backend", ["c", "python"])
# (A hub with thousands of legs is rejected too, see above, but greedy itself needs minutes on it.)
@pytest.mark.parametrize("family,k", [("hyper", 1500), ("disc", 2000)])
def test_work_guard_falls_back_to_greedy_with_a_warning(backend: str, family: str, k: int) -> None:
    if backend == "c" and get_c_lib() is None:
        pytest.skip("C99 backend not available")
    inputs, sd = _shape(family, k)
    terms = [frozenset(t) for t in inputs]
    out: frozenset = frozenset()  # open legs are summed: thousands of output legs would be absurd
    greedy = ssa_to_linear(len(terms), _greedy_ssa(terms, out, _int_sizes(terms, sd)))
    opt = Optimizer("1shot", backend=backend)  # type: ignore[arg-type]
    with pytest.warns(RuntimeWarning, match="work guard rejected"):
        path = opt(terms, out, sd)
    assert path == greedy
    assert opt.last_search is not None and opt.last_search.backend == "fallback_greedy"
    with pytest.warns(RuntimeWarning, match="work guard rejected"):
        ssa = find_path(terms, out, sd, backend=backend, path_format="ssa")  # type: ignore[arg-type]
    assert ssa_to_linear(len(terms), ssa) == greedy


def test_cotengra_bridge_shares_the_fallback() -> None:
    pytest.importorskip("cotengra")
    from einpath import cotengra_reconfigure, to_cotengra_tree

    inputs, sd = _shape("disc", 900)
    for fn in (to_cotengra_tree, cotengra_reconfigure):
        with pytest.warns(RuntimeWarning, match="work guard rejected"):
            tree = fn(inputs, (), sd)
        assert tree.is_complete()


# ---------------------------------------------------------------------------------------------
# Engine limits: success at 16,384 tensors and 32,768 indices, fallback one above
# ---------------------------------------------------------------------------------------------


@needs_c
def test_tensor_limit_runs_the_engine_and_one_more_falls_back() -> None:
    inputs, sd = _tree(MAX_TENSORS, seed=3)
    opt = Optimizer("raw_1shot", backend="c")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = opt(inputs, (), sd)
    assert opt.last_search is not None and opt.last_search.backend == "c" and len(path) == MAX_TENSORS - 1
    inputs, sd = _tree(MAX_TENSORS + 1, seed=3)
    with pytest.warns(RuntimeWarning, match="16385 tensors with 16384 indices exceed einpath's engine limits"):
        path = opt(inputs, (), sd)
    assert opt.last_search.backend == "fallback_greedy" and len(path) == MAX_TENSORS


@needs_c
def test_index_limit_runs_the_engine_on_a_torus_and_one_more_falls_back() -> None:
    inputs, sd = _lattice(128, 128, torus=True)  # 16,384 tensors and exactly 32,768 indices
    assert len(inputs) == MAX_TENSORS and len(sd) == MAX_INDICES
    opt = Optimizer("raw_1shot", backend="c")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = opt(inputs, (), sd)
    assert opt.last_search is not None and opt.last_search.backend == "c" and len(path) == MAX_TENSORS - 1
    inputs = [(*inputs[0], "open"), *inputs[1:]]
    sd = {**sd, "open": 2}
    with pytest.warns(RuntimeWarning, match="16384 tensors with 32769 indices exceed"):
        path = opt(inputs, ("open",), sd)
    assert opt.last_search.backend == "fallback_greedy" and len(path) == MAX_TENSORS - 1


# ---------------------------------------------------------------------------------------------
# Allocation failure inside the C engine: warning plus the greedy path
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fault_lib(tmp_path_factory):
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc or sys.platform == "win32":
        pytest.skip("needs a C compiler on a POSIX system")
    lib_path = tmp_path_factory.mktemp("fault") / "libeinpath_fault.so"
    cmd = [cc, "-O1", "-std=c99", "-shared", "-fPIC", "-DEINPATH_FAULT_LIB_ONLY",
           str(HERE / "c" / "engine_sanitizer_test.c"), "-lm", "-o", str(lib_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.skip(f"could not build the fault-injection engine: {proc.stderr[:300]}")
    lib = engine._configure_cdll(ctypes.CDLL(str(lib_path)))
    lib.einpath_test_fail_at.argtypes = [ctypes.c_int64]
    lib.einpath_test_fail_at.restype = None
    lib.einpath_test_alloc_calls.argtypes = []
    lib.einpath_test_alloc_calls.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize("mode,variant", [("1shot", "compact"), ("raw_1shot", "linear30")])
def test_every_allocation_failure_falls_back_to_greedy(fault_lib, monkeypatch, mode: str, variant: str) -> None:
    monkeypatch.setattr(engine, "_C_LIB", fault_lib)
    monkeypatch.setattr(engine, "_C_LIB_TRIED", True)
    inputs, sd = _lattice(5, 6, dim=3)
    terms = [frozenset(t) for t in inputs]
    greedy = ssa_to_linear(len(terms), _greedy_ssa(terms, frozenset(), _int_sizes(terms, sd)))
    opt = Optimizer(mode, variant, backend="c")  # type: ignore[arg-type]
    fault_lib.einpath_test_fail_at(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = opt(terms, frozenset(), sd)
    n_alloc = int(fault_lib.einpath_test_alloc_calls())
    assert n_alloc > 50 and opt.last_search is not None and opt.last_search.backend == "c"
    try:
        for k in range(1, n_alloc + 1):
            fault_lib.einpath_test_fail_at(k)
            with pytest.warns(RuntimeWarning, match="out_of_memory"):
                path = opt(terms, frozenset(), sd)
            assert path == greedy and opt.last_search.backend == "fallback_greedy"
    finally:
        fault_lib.einpath_test_fail_at(-1)
    assert opt(terms, frozenset(), sd) == clean


# ---------------------------------------------------------------------------------------------
# Same results without opt_einsum
# ---------------------------------------------------------------------------------------------

_CHILD = r"""
import json, sys, warnings
sys.modules["opt_einsum"] = None  # make every import of opt_einsum fail
from einpath import Optimizer, find_path
from einpath.optimizer import _BaseOptimizer
assert _BaseOptimizer.__module__ == "einpath.optimizer"
cases = json.load(sys.stdin)
results = []
for inputs, output, sizes, kw in cases:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lin = find_path(inputs, output, sizes, **kw)
        ssa = find_path(inputs, output, sizes, path_format="ssa", mode=kw["mode"]) if "memory_limit" not in kw else None
    results.append({"linear": lin, "ssa": ssa, "warnings": sorted({str(w.category.__name__) for w in caught})})
print(json.dumps(results))
"""


def _contract_cases() -> list:
    cases = []
    for inputs, sd in (_lattice(46, 46), _shape("hyper", 1500), _shape("disc", 3000)):
        cases.append(([list(t) for t in inputs], [], sd, {"mode": "1shot"}))
    inputs, sd = _tree(MAX_TENSORS + 1, seed=5)
    cases.append(([list(t) for t in inputs], [], sd, {"mode": "raw_1shot"}))
    for rows, limit in ((8, 64), (30, 256)):  # memory limits below and above 512 tensors
        inputs, sd = _lattice(rows, rows, dim=2)
        cases.append(([list(t) for t in inputs], [], sd, {"mode": "1shot", "memory_limit": limit}))
    return cases


def test_paths_are_identical_without_opt_einsum() -> None:
    pytest.importorskip("opt_einsum")
    cases = _contract_cases()
    proc = subprocess.run([sys.executable, "-c", _CHILD], input=json.dumps(cases), capture_output=True,
                          text=True, check=False, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    child = json.loads(proc.stdout)
    for (inputs, output, sizes, kw), got in zip(cases, child, strict=True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lin = [list(step) for step in find_path(inputs, output, sizes, **kw)]
            ssa = None
            if "memory_limit" not in kw:
                ssa = [list(step) for step in find_path(inputs, output, sizes, path_format="ssa", mode=kw["mode"])]
        assert got["linear"] == lin
        assert got["ssa"] == ssa
        assert got["warnings"] == sorted({w.category.__name__ for w in caught})
