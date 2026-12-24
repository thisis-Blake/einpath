"""Core tests for einpath.Optimizer and einpath.find_path.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import random
import warnings
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pytest

import einpath
from einpath import Optimizer, SearchStats, find_path
from einpath._rules import LINEAR_CONTROL_WEIGHTS

np = pytest.importorskip("numpy")
oe = pytest.importorskip("opt_einsum")

from opt_einsum.paths import PathOptimizer, linear_to_ssa  # noqa: E402
from opt_einsum.testing import rand_equation  # noqa: E402

MODES = ("raw_1shot", "1shot", "fast", "balanced")
VARIANTS = ("compact", "primary")
NUMPY_GREEDY = ("greedy", 2**62)


@dataclass(frozen=True)
class _TestGraph:
    graph_id: str
    family: str
    inputs: tuple[tuple[str, ...], ...]
    output: tuple[str, ...]
    size_dict: dict[str, int]

    @property
    def n_tensors(self) -> int:
        return len(self.inputs)

    @property
    def n_indices(self) -> int:
        return len(self.size_dict)


def _build_graph(
    graph_id: str,
    family: str,
    inputs: list[list[str]] | list[tuple[str, ...]],
    output: list[str] | tuple[str, ...],
    size_dict: dict[str, int],
) -> _TestGraph:
    clean_in = tuple(tuple(dict.fromkeys(legs)) for legs in inputs if legs)
    used = {ix for legs in clean_in for ix in legs}
    clean_out = tuple(dict.fromkeys(ix for ix in output if ix in used))
    clean_sd = {ix: int(size_dict[ix]) for ix in sorted(used)}
    return _TestGraph(graph_id, family, clean_in, clean_out, clean_sd)


def _gen_brickwall(rows: int, cols: int, depth: int, n_open: int, seed: int) -> _TestGraph:
    rng = random.Random(seed)
    n_q = rows * cols
    eh = [((r * cols + c), (r * cols + c + 1)) for r in range(rows) for c in range(cols - 1)]
    ev = [((r * cols + c), ((r + 1) * cols + c)) for r in range(rows - 1) for c in range(cols)]
    pats = [
        [e for e in eh if (e[0] % cols) % 2 == 0],
        [e for e in eh if (e[0] % cols) % 2 == 1],
        [e for e in ev if (e[0] // cols) % 2 == 0],
        [e for e in ev if (e[0] // cols) % 2 == 1],
    ]
    wires: list[str | None] = [None] * n_q
    wc = 0
    raw: list[list[str]] = []
    for lay in range(depth):
        for u, v in pats[lay % 4]:
            legs: list[str] = []
            if wires[u] is not None:
                legs.append(wires[u])
            if wires[v] is not None:
                legs.append(wires[v])
            nu, nv = f"w{wc}", f"w{wc + 1}"
            wc += 2
            wires[u], wires[v] = nu, nv
            legs.extend((nu, nv))
            raw.append(legs)
    open_q = set(rng.sample(range(n_q), n_open)) if n_open else set()
    closed = {wires[q] for q in range(n_q) if wires[q] is not None and q not in open_q}
    out = [wires[q] for q in sorted(open_q) if wires[q] is not None]
    trimmed = [[ix for ix in t if ix not in closed] for t in raw]
    trimmed = [t for t in trimmed if len(t) >= 2]
    sd = {ix: 2 for t in trimmed for ix in t}
    return _build_graph(f"bw_{rows}x{cols}_d{depth}", "quantum_circuit", trimmed, out, sd)


def _gen_qaoa(n_qubits: int, deg: int, p_layers: int, seed: int) -> _TestGraph:
    rng = random.Random(seed)
    legs: list[list[str]] = []
    sd: dict[str, int] = {}
    wires = [f"q{q}_0" for q in range(n_qubits)]
    for w in wires:
        sd[w] = 2
    edges: set[tuple[int, int]] = set()
    while len(edges) < (n_qubits * deg) // 2:
        u, v = rng.sample(range(n_qubits), 2)
        edges.add((min(u, v), max(u, v)))
    for layer in range(p_layers):
        for u, v in sorted(edges):
            legs.append([wires[u], wires[v]])
        nxt = [f"q{q}_{layer + 1}" for q in range(n_qubits)]
        for q in range(n_qubits):
            sd[nxt[q]] = 2
            legs.append([wires[q], nxt[q]])
        wires = nxt
    return _build_graph(f"qaoa_{n_qubits}_p{p_layers}", "hypergraph", legs, [], sd)


def _gen_lattice(shape: tuple[int, ...], *, cyclic: bool, bonds: tuple[int, ...], seed: int) -> _TestGraph:
    rng = random.Random(seed)
    if len(shape) == 2:
        rows, cols = shape
        coords = [(r, c) for r in range(rows) for c in range(cols)]
        cid = {pt: i for i, pt in enumerate(coords)}
        legs: list[list[str]] = [[] for _ in coords]
        sd: dict[str, int] = {}
        ec = 0
        for r in range(rows):
            for c in range(cols):
                u = cid[(r, c)]
                if c + 1 < cols or cyclic:
                    v = cid[(r, (c + 1) % cols)]
                    ix = f"e{ec}"
                    ec += 1
                    legs[u].append(ix)
                    legs[v].append(ix)
                    sd[ix] = rng.choice(bonds)
                if r + 1 < rows or cyclic:
                    v = cid[((r + 1) % rows, c)]
                    ix = f"e{ec}"
                    ec += 1
                    legs[u].append(ix)
                    legs[v].append(ix)
                    sd[ix] = rng.choice(bonds)
        return _build_graph(f"lat_{rows}x{cols}", "lattice", legs, [], sd)
    sx, sy, sz = shape
    coords3 = [(x, y, z) for x in range(sx) for y in range(sy) for z in range(sz)]
    cid3 = {pt: i for i, pt in enumerate(coords3)}
    legs = [[] for _ in coords3]
    sd = {}
    ec = 0
    for x in range(sx):
        for y in range(sy):
            for z in range(sz):
                u = cid3[(x, y, z)]
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    nx, ny, nz = x + dx, y + dy, z + dz
                    if nx < sx and ny < sy and nz < sz:
                        v = cid3[(nx, ny, nz)]
                    elif cyclic:
                        v = cid3[(nx % sx, ny % sy, nz % sz)]
                    else:
                        continue
                    ix = f"e{ec}"
                    ec += 1
                    legs[u].append(ix)
                    legs[v].append(ix)
                    sd[ix] = rng.choice(bonds)
    return _build_graph(f"lat_{sx}x{sy}x{sz}", "lattice", legs, [], sd)


def _gen_plaquette_hyper(rows: int, cols: int, seed: int) -> _TestGraph:
    rng = random.Random(seed)
    legs: list[list[str]] = []
    sd: dict[str, int] = {}
    for r in range(rows):
        for c in range(cols):
            sd[f"s{r}_{c}"] = 2
    for r in range(rows - 1):
        for c in range(cols - 1):
            tri = [f"s{r}_{c}", f"s{r}_{c + 1}", f"s{r + 1}_{c}"]
            if rng.random() < 0.5:
                tri.append(f"s{r + 1}_{c + 1}")
            legs.append(tri)
    return _build_graph(f"sg_{rows}x{cols}", "hypergraph", legs, [], sd)


def _gen_ml_mpo(length: int, layers: int, seed: int) -> _TestGraph:
    rng = random.Random(seed)
    legs: list[list[str]] = [[] for _ in range(length * layers)]
    sd: dict[str, int] = {}
    ec = 0
    for lay in range(layers):
        for pos in range(length):
            u = lay * length + pos
            if pos + 1 < length:
                ix = f"b{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + 1].append(ix)
                sd[ix] = rng.choice([2, 3])
            if lay + 1 < layers:
                ix = f"v{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + length].append(ix)
                sd[ix] = rng.choice([2, 3, 4])
    out = []
    for k, pos in enumerate((0, length - 1)):
        ix = f"o{k}"
        legs[pos].append(ix)
        sd[ix] = 2
        out.append(ix)
    return _build_graph(f"mpo_{length}x{layers}", "ml_tensor", legs, out, sd)


def _gen_ml_transformer(n_blocks: int, seed: int) -> _TestGraph:
    rng = random.Random(seed)
    legs: list[list[str]] = []
    sd: dict[str, int] = {"d0": 3, "s0": 2}
    out = ["d0", "s0"]
    cur_d, cur_s = "d0", "s0"
    for b in range(n_blocks):
        hd, kd, vd, md, ff, ns, nd = (
            f"h{b}",
            f"k{b}",
            f"v{b}",
            f"m{b}",
            f"f{b}",
            f"s{b + 1}",
            f"d{b + 1}",
        )
        for nm in (hd, kd, vd, md, ff, ns, nd):
            sd[nm] = rng.choice([2, 3])
        legs.append([cur_s, cur_d, hd, kd])
        legs.append([ns, cur_d, hd, kd])
        legs.append([ns, cur_d, hd, vd])
        legs.append([hd, vd, md])
        legs.append([md, ff])
        legs.append([ff, nd])
        cur_s, cur_d = ns, nd
    out.extend([cur_s, cur_d])
    return _build_graph(f"xform_{n_blocks}", "ml_tensor", legs, out, sd)


NETWORKS: dict[str, Callable[[], _TestGraph]] = {
    "brickwall_3x3_open": lambda: _gen_brickwall(3, 3, 6, 3, seed=1),
    "qaoa_hyperedges": lambda: _gen_qaoa(12, 3, 2, seed=2),
    "peps_4x4_open": lambda: _gen_lattice((4, 4), cyclic=False, bonds=(2, 3), seed=3),
    "peps_4x4_torus": lambda: _gen_lattice((4, 4), cyclic=True, bonds=(2,), seed=4),
    "ising_3x3x2": lambda: _gen_lattice((3, 3, 2), cyclic=False, bonds=(2,), seed=5),
    "spin_glass_hyper": lambda: _gen_plaquette_hyper(5, 5, seed=6),
    "ml_mpo_mps": lambda: _gen_ml_mpo(6, 2, seed=7),
    "ml_tucker_ring": lambda: _gen_lattice((3, 4), cyclic=True, bonds=(2, 3), seed=8),
    "ml_transformer": lambda: _gen_ml_transformer(2, seed=9),
}


def _equation(graph: _TestGraph) -> str:
    symbol = {ix: oe.get_symbol(i) for i, ix in enumerate(sorted(graph.size_dict))}
    lhs = ",".join("".join(symbol[ix] for ix in legs) for legs in graph.inputs)
    return f"{lhs}->{''.join(symbol[ix] for ix in graph.output)}"


def _shapes(graph: _TestGraph) -> list[tuple[int, ...]]:
    return [tuple(graph.size_dict[ix] for ix in legs) for legs in graph.inputs]


def _search(graph: _TestGraph, optimizer: Optimizer) -> list[tuple[int, ...]]:
    return optimizer([frozenset(legs) for legs in graph.inputs], frozenset(graph.output), graph.size_dict)


def _exact_flops(graph: _TestGraph, linear_path: list[tuple[int, ...]]) -> int:
    ssa = [(int(a), int(b)) for a, b in linear_to_ssa(linear_path)]
    n = graph.n_tensors
    assert len(ssa) == n - 1
    rem_count: Counter[str] = Counter(ix for legs in graph.inputs for ix in legs)
    out_set = set(graph.output)
    active: dict[int, frozenset[str]] = {i: frozenset(legs) for i, legs in enumerate(graph.inputs)}
    total = 0
    for step, (u, v) in enumerate(ssa):
        lu = active.pop(u)
        lv = active.pop(v)
        inv = lu | lv
        total += math.prod(graph.size_dict[ix] for ix in inv)
        res = set()
        for ix in inv:
            cnt = (ix in lu) + (ix in lv)
            keep = (ix in out_set) or (rem_count[ix] > cnt)
            rem_count[ix] = rem_count[ix] - cnt + (1 if keep else 0)
            if keep:
                res.add(ix)
        active[n + step] = frozenset(res)
    assert len(active) == 1 and next(iter(active.values())) == out_set
    return total


# ---------------------------------------------------------------------------------------------
# Exact numerical parity against NumPy and opt_einsum (72 parametrized cases)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", NETWORKS)
def test_contraction_matches_numpy_and_opt_einsum(name: str, mode: Any, variant: Any) -> None:
    graph = NETWORKS[name]()
    assert graph.n_indices <= 52, "np.einsum only accepts 52 ASCII letters"
    equation, shapes = _equation(graph), _shapes(graph)
    optimizer = Optimizer(mode, variant)
    rng = np.random.default_rng(20261223)

    ints = [rng.integers(-9, 10, size=shape) for shape in shapes]
    got = oe.contract(equation, *ints, optimize=optimizer)
    np.testing.assert_array_equal(got, np.einsum(equation, *ints, optimize=NUMPY_GREEDY))
    np.testing.assert_array_equal(got, oe.contract(equation, *ints, optimize="greedy"))
    assert optimizer.last_search is not None
    assert optimizer.last_search.backend in {"c", "python"}

    if graph.family == "quantum_circuit":
        floats = [rng.normal(size=s) + 1j * rng.normal(size=s) for s in shapes]
    else:
        floats = [rng.uniform(0.1, 1.0, size=s) for s in shapes]
    ours_f = oe.contract(equation, *floats, optimize=optimizer)
    assert np.allclose(ours_f, np.einsum(equation, *floats, optimize=NUMPY_GREEDY), rtol=1e-9)
    assert np.allclose(ours_f, oe.contract(equation, *floats, optimize="greedy"), rtol=1e-9)


def test_matches_unoptimized_einsum_loop() -> None:
    rng = np.random.default_rng(5)
    for seed in range(25):
        equation, shapes = rand_equation(6, 3, n_out=seed % 3, d_min=2, d_max=4, seed=seed)
        arrays = [rng.integers(-9, 10, size=shape) for shape in shapes]
        expected = np.einsum(equation, *arrays, optimize=False)
        for variant in (*VARIANTS, "linear"):
            got = oe.contract(equation, *arrays, optimize=Optimizer(variant=variant))
            np.testing.assert_array_equal(got, expected)


def test_circuit_amplitudes_match_state_vector_simulation() -> None:
    rng = np.random.default_rng(11)
    n_qubits, layers = 6, 5
    state = np.zeros((2,) * n_qubits, dtype=complex)
    state[(0,) * n_qubits] = 1.0
    wires = list(range(n_qubits))
    operands: list[Any] = []
    for q in wires:
        operands += [np.array([1.0, 0.0]), [q]]
    fresh = n_qubits
    for layer in range(layers):
        for q in range(layer % 2, n_qubits - 1, 2):
            matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            gate = np.linalg.qr(matrix)[0].reshape(2, 2, 2, 2)
            operands += [gate, [fresh, fresh + 1, wires[q], wires[q + 1]]]
            wires[q], wires[q + 1] = fresh, fresh + 1
            fresh += 2
            state = np.moveaxis(
                np.tensordot(gate, state, axes=[[2, 3], [q, q + 1]]), [0, 1], [q, q + 1]
            )
    for mode in MODES:
        amplitudes = oe.contract(*operands, wires, optimize=Optimizer(mode))
        assert np.allclose(amplitudes, state, atol=1e-12)
        assert np.isclose(np.linalg.norm(amplitudes), 1.0)


# ---------------------------------------------------------------------------------------------
# Determinism, monotonicity, small-graph quality, and standalone find_path
# ---------------------------------------------------------------------------------------------


def test_one_shot_determinism_and_monotonicity() -> None:
    graph = _gen_qaoa(16, 3, 2, seed=21)
    raw = _search(graph, Optimizer("raw_1shot"))
    single = _search(graph, Optimizer("1shot"))
    assert all(_search(graph, Optimizer("1shot")) == single for _ in range(3))
    timed = Optimizer("fast")
    fast_path = _search(graph, timed)
    assert _exact_flops(graph, fast_path) <= _exact_flops(graph, single) <= _exact_flops(graph, raw)
    assert timed.last_search is not None and timed.last_search.restarts > 1

    custom = Optimizer(time_budget_ms=30.0, polish_k=6)
    c_path = _search(graph, custom)
    assert _exact_flops(graph, c_path) <= _exact_flops(graph, raw)


def test_small_networks_never_lose_to_opt_einsum_auto() -> None:
    optimizer = Optimizer("1shot")
    for n in range(3, 8):
        for seed in range(40):
            equation, shapes = rand_equation(n, 3 if n > 3 else 2, n_out=seed % 3, seed=seed)
            lhs, rhs = equation.split("->")
            graph = _build_graph(
                f"small_{n}_{seed}",
                "random",
                [list(t) for t in lhs.split(",")],
                list(rhs),
                {
                    ix: d
                    for t, s in zip(lhs.split(","), shapes, strict=True)
                    for ix, d in zip(t, s, strict=True)
                },
            )
            auto, _ = oe.contract_path(equation, *shapes, shapes=True, optimize="auto")
            assert _exact_flops(graph, _search(graph, optimizer)) <= _exact_flops(graph, auto), (n, seed)


def test_find_path_linear_and_ssa_formats() -> None:
    graph = NETWORKS["peps_4x4_open"]()
    lin = find_path(graph.inputs, graph.output, graph.size_dict, path_format="linear")
    ssa = find_path(graph.inputs, graph.output, graph.size_dict, path_format="ssa")
    assert len(lin) == graph.n_tensors - 1
    assert len(ssa) == graph.n_tensors - 1
    norm_lin = [tuple(sorted((int(a), int(b)))) for a, b in linear_to_ssa(lin)]
    norm_ssa = [tuple(sorted((int(a), int(b)))) for a, b in ssa]
    assert norm_lin == norm_ssa


def test_linear_variant_default_and_custom_weights() -> None:
    graph = NETWORKS["peps_4x4_torus"]()
    p_def = find_path(graph.inputs, graph.output, graph.size_dict, variant="linear")
    p_explicit = find_path(
        graph.inputs,
        graph.output,
        graph.size_dict,
        variant="linear",
        weights=LINEAR_CONTROL_WEIGHTS,
    )
    assert p_def == p_explicit
    p_custom = find_path(
        graph.inputs,
        graph.output,
        graph.size_dict,
        variant="linear",
        weights=[1.0] + [0.0] * 23,
    )
    assert _exact_flops(graph, p_custom) > 0


# ---------------------------------------------------------------------------------------------
# Edge cases, >64 indices, large 500-tensor graphs, and oversized fallback
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("equation", "shapes"),
    [
        ("ab->ba", [(2, 3)]),
        ("ab,bc->ac", [(2, 3), (3, 4)]),
        ("aab,bc,cd->d", [(3, 3, 2), (2, 4), (4, 5)]),
        ("ab,cd,ef->abcdef", [(2, 3), (3, 2), (2, 2)]),
        ("ab,bc,de,ef,g->acdfg", [(2, 3), (3, 2), (2, 4), (4, 2), (3,)]),
        (",ab,bc,->ac", [(), (2, 3), (3, 4), ()]),
        ("ab,bc,cd,da->", [(1, 3), (3, 1), (1, 2), (2, 1)]),
        ("ab,ab,ab,ab->ab", [(3, 4)] * 4),
        ("za,zb,zc,zd,ze->abcde", [(6, 2)] * 5),
        ("ab,ab,bc,bd,be->acde", [(2, 3), (2, 3), (3, 2), (3, 2), (3, 2)]),
        ("ab,bc,cd,xy,yz->ax", [(2, 0), (0, 3), (3, 2), (2, 2), (2, 2)]),
    ],
)
def test_awkward_inputs(equation: str, shapes: list[tuple[int, ...]]) -> None:
    rng = np.random.default_rng(3)
    arrays = [rng.integers(-9, 10, size=shape) for shape in shapes]
    for mode in ("1shot", "fast"):
        got = oe.contract(equation, *arrays, optimize=Optimizer(mode))
        np.testing.assert_array_equal(got, np.einsum(equation, *arrays))


def test_broadcast_dimensions_and_mixed_label_types() -> None:
    rng = np.random.default_rng(4)
    arrays = [rng.integers(-9, 10, size=s) for s in [(4, 1), (5, 3), (3, 2), (2, 6)]]
    got = oe.contract("ab,bc,cd,de->ae", *arrays, optimize=Optimizer())
    np.testing.assert_array_equal(got, oe.contract("ab,bc,cd,de->ae", *arrays, optimize="greedy"))

    terms = [frozenset({1, "a"}), frozenset({"a", (2, 3)}), frozenset({(2, 3), 4}), frozenset({4, 5})]
    sizes = {1: 3, "a": 4, (2, 3): 5, 4: 6, 5: 7}
    path = Optimizer()(terms, frozenset({1, 5}), sizes)
    assert len(path) == 3 and all(len(step) == 2 for step in path)


def test_index_on_every_tensor_does_not_change_path() -> None:
    n, batch = 160, 16
    terms = [frozenset({f"c{i}", f"c{i + 1}"}) for i in range(n)]
    sizes = {f"c{i}": 2 + i % 3 for i in range(n + 1)} | {"batch": batch}
    ends = frozenset({"c0", f"c{n}"})
    optimizer = Optimizer()
    plain = optimizer(terms, ends, sizes)
    batched = optimizer([t | {"batch"} for t in terms], ends | {"batch"}, sizes)
    assert batched == plain


def test_more_than_64_indices_and_large_500_tensor_graph() -> None:
    # 500-tensor 20x25 lattice (>950 indices, crossing 15 64-bit bitmask words)
    graph = _gen_lattice((20, 25), cyclic=False, bonds=(2,), seed=77)
    assert graph.n_tensors == 500
    assert graph.n_indices > 900
    opt = Optimizer("1shot")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = _search(graph, opt)
    assert opt.last_search is not None
    assert opt.last_search.backend == "c"
    assert len(path) == 499
    assert _exact_flops(graph, path) > 0


def test_networks_beyond_engine_limits_fall_back_with_warning() -> None:
    # 3 tensors but 32,801 indices: beyond the v0.2 engine's 32,768-index limit.
    half = 16_400
    terms = [
        frozenset({f"a{i}" for i in range(half)} | {"x"}),
        frozenset({f"b{i}" for i in range(half)} | {"x"}),
        frozenset({"x", "y"}),
    ]
    sizes = {ix: 2 for t in terms for ix in t}
    opt = Optimizer("1shot")
    with pytest.warns(RuntimeWarning, match="3 tensors with 32801 indices exceed"):
        path = opt(terms, frozenset({"y"}), sizes)
    assert opt.last_search is not None
    assert opt.last_search.backend == "fallback_greedy"
    assert len(path) == 2


# ---------------------------------------------------------------------------------------------
# Memory limits
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["brickwall_3x3_open", "peps_4x4_torus", "ml_mpo_mps", "ml_transformer"])
def test_memory_limit_holds_and_is_no_worse_than_greedy(name: str) -> None:
    graph = NETWORKS[name]()
    equation, shapes = _equation(graph), _shapes(graph)
    rng = np.random.default_rng(8)
    arrays = [rng.integers(-9, 10, size=shape) for shape in shapes]
    expected = oe.contract(equation, *arrays, optimize="greedy")
    optimizer = Optimizer()
    free_path, free = oe.contract_path(equation, *arrays, optimize=optimizer)
    output_size = math.prod(graph.size_dict[ix] for ix in graph.output)
    peak = int(free.largest_intermediate)

    same_path, _ = oe.contract_path(equation, *arrays, optimize=optimizer, memory_limit=peak)
    assert same_path == free_path
    assert optimizer.last_search is not None and not optimizer.last_search.memory_limited

    limited_somewhere = False
    for limit in {max(output_size, math.prod(s)) for s in shapes} | {peak // 2, peak // 4}:
        path, info = oe.contract_path(equation, *arrays, optimize=optimizer, memory_limit=limit)
        _, greedy_info = oe.contract_path(equation, *arrays, optimize="greedy", memory_limit=limit)
        assert optimizer.last_search is not None
        limited_somewhere |= optimizer.last_search.memory_limited
        sizes = _step_sizes(graph, path)
        assert all(size <= limit for size in sizes[:-1])
        if optimizer.last_search.memory_limited:
            assert info.opt_cost <= greedy_info.opt_cost
        if info.opt_cost < 1e8:
            np.testing.assert_array_equal(oe.contract(equation, *arrays, optimize=path), expected)
    assert limited_somewhere


def _step_sizes(graph: _TestGraph, path: list[tuple[int, ...]]) -> list[int]:
    remaining = [frozenset(legs) for legs in graph.inputs]
    sizes = []
    for step in path:
        picked = [remaining.pop(i) for i in sorted(step, reverse=True)]
        result = frozenset().union(*picked) & frozenset(graph.output).union(*remaining)
        remaining.append(result)
        sizes.append(math.prod(graph.size_dict[ix] for ix in result))
    assert len(remaining) == 1
    return sizes


@pytest.mark.parametrize("unlimited", [None, -1, math.inf])
def test_unlimited_memory_spellings(unlimited: Any) -> None:
    graph = NETWORKS["peps_4x4_torus"]()
    terms = [frozenset(legs) for legs in graph.inputs]
    optimizer = Optimizer()
    assert optimizer(terms, frozenset(), graph.size_dict, unlimited) == _search(graph, optimizer)
    assert optimizer.last_search is not None and not optimizer.last_search.memory_limited


# ---------------------------------------------------------------------------------------------
# Interface, thread safety, and NumPy / contract_expression integration
# ---------------------------------------------------------------------------------------------


def test_is_path_optimizer_and_validates_arguments() -> None:
    optimizer = Optimizer()
    assert isinstance(optimizer, PathOptimizer)
    assert isinstance(einpath.__version__, str)
    assert (optimizer.mode, optimizer.variant) == ("1shot", "compact")
    assert "Optimizer(" in repr(optimizer)

    with pytest.raises(ValueError, match="mode must be one of"):
        Optimizer("5ms")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="variant must be one of"):
        Optimizer(variant="huge")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend must be one of"):
        Optimizer(backend="cuda")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="time_budget_ms"):
        Optimizer(time_budget_ms=-5.0)
    with pytest.raises(ValueError, match="polish_k"):
        Optimizer(polish_k=12)
    with pytest.raises(ValueError, match="weights"):
        Optimizer(variant="compact", weights=[0.0] * 24)
    with pytest.raises(ValueError, match="weights must have length 24"):
        Optimizer(variant="linear", weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="path_format"):
        find_path(["ab", "bc"], "ac", {"a": 2, "b": 2, "c": 2}, path_format="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="appear in no input"):
        optimizer([frozenset("ab"), frozenset("bc")], frozenset("az"), dict.fromkeys("abcz", 2))
    with pytest.raises(ValueError, match="at least one input"):
        optimizer([], frozenset(), {})


def test_thread_safety_and_instance_reuse() -> None:
    graphs = [NETWORKS[name]() for name in NETWORKS]
    optimizer = Optimizer()
    expected = [_search(graph, Optimizer()) for graph in graphs]
    assert [_search(graph, optimizer) for graph in graphs] == expected
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda g: _search(g, optimizer), graphs * 6))
    assert results == expected * 6
    assert isinstance(optimizer.last_search, SearchStats)


def test_works_in_contract_expression_and_numpy() -> None:
    graph = NETWORKS["peps_4x4_open"]()
    equation, shapes = _equation(graph), _shapes(graph)
    rng = np.random.default_rng(12)
    arrays = [rng.integers(-9, 10, size=shape) for shape in shapes]
    expected = np.einsum(equation, *arrays, optimize=NUMPY_GREEDY)

    expression = oe.contract_expression(equation, *shapes, optimize=Optimizer())
    np.testing.assert_array_equal(expression(*arrays), expected)

    path, info = oe.contract_path(equation, *arrays, optimize=Optimizer())
    assert path == info.path
    np.testing.assert_array_equal(np.einsum(equation, *arrays, optimize=["einsum_path", *path]), expected)


def test_no_warnings_inside_engine_limits() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in NETWORKS:
            _search(NETWORKS[name](), Optimizer())
