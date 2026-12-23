"""Optional cotengra bridge tests (skipped cleanly if cotengra is not installed).

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import pytest

ctg = pytest.importorskip("cotengra")
np = pytest.importorskip("numpy")
oe = pytest.importorskip("opt_einsum")

from einpath import cotengra_reconfigure, to_cotengra_tree  # noqa: E402


def _make_grid_4x4() -> tuple[list[tuple[str, ...]], tuple[str, ...], dict[str, int]]:
    rows, cols = 4, 4
    legs: list[list[str]] = [[] for _ in range(rows * cols)]
    sd: dict[str, int] = {}
    ec = 0
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                ix = f"h_{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + 1].append(ix)
                sd[ix] = 2
            if r + 1 < rows:
                ix = f"v_{ec}"
                ec += 1
                legs[u].append(ix)
                legs[u + cols].append(ix)
                sd[ix] = 2
    return [tuple(x) for x in legs], (), sd


def test_to_cotengra_tree_and_reconfigure_multi_char_labels() -> None:
    inputs, output, sd = _make_grid_4x4()
    tr0 = to_cotengra_tree(inputs, output, sd, mode="raw_1shot")
    tr1 = cotengra_reconfigure(inputs, output, sd, subtree_size=8, mode="1shot")
    assert tr1.total_flops() <= tr0.total_flops()
    assert len(tr1.get_path()) == len(inputs) - 1

    # Verify numerical parity with opt_einsum using the reconfigured path
    sym = {ix: oe.get_symbol(i) for i, ix in enumerate(sorted(sd))}
    eq = ",".join("".join(sym[ix] for ix in t) for t in inputs) + "->"
    rng = np.random.default_rng(42)
    arrays = [rng.normal(size=tuple(sd[ix] for ix in t)) for t in inputs]
    ours = oe.contract(eq, *arrays, optimize=tr1.get_path())
    ref = oe.contract(eq, *arrays, optimize="greedy")
    assert np.allclose(ours, ref, rtol=1e-9)


def test_cotengra_reconfigure_single_char_and_int_labels_and_python_backend() -> None:
    # Single-char labels (direct fast path without remap)
    inputs_sc = [("a", "b"), ("b", "c", "d"), ("c", "e"), ("d", "e", "f"), ("f", "a")]
    sd_sc = dict.fromkeys("abcdef", 3)
    tr_sc = cotengra_reconfigure(inputs_sc, (), sd_sc, subtree_size=8, backend="python")
    assert tr_sc.total_flops() > 0

    # Integer labels (remapped automatically and restored)
    inputs_int = [(0, 1), (1, 2, 3), (2, 4), (3, 4, 5), (5, 0)]
    sd_int = dict.fromkeys(range(6), 3)
    tr_int = cotengra_reconfigure(
        inputs_int, (), sd_int, subtree_size=8, reconf_opts={"maxiter": 64}
    )
    assert tr_int.total_flops() == tr_sc.total_flops()
    assert len(tr_int.get_path()) == 4
