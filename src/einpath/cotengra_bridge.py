"""Optional cotengra bridge helpers for initializing and reconfiguring ContractionTrees.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from einpath.optimizer import DEFAULT_SEED, Backend, Mode, Variant, find_path


def _import_cotengra() -> Any:
    try:
        import cotengra as ctg
    except ImportError as exc:
        raise ImportError(
            "cotengra is required for einpath.to_cotengra_tree / einpath.cotengra_reconfigure; "
            "install it with `pip install cotengra`"
        ) from exc
    return ctg


def _needs_symbol_remap(inputs: Sequence[Collection[Any]], output: Collection[Any]) -> bool:
    for term in inputs:
        if any(not isinstance(ix, str) or len(ix) != 1 for ix in term):
            return True
    return any(not isinstance(ix, str) or len(ix) != 1 for ix in output)


def _to_single_char_symbols(
    ctg: Any,
    inputs: Sequence[Collection[Any]],
    output: Collection[Any],
    size_dict: Mapping[Any, int],
) -> tuple[list[tuple[str, ...]], tuple[str, ...], dict[str, int]]:
    ordered: list[Any] = []
    seen: set[Any] = set()
    for term in inputs:
        for ix in term:
            if ix not in seen:
                seen.add(ix)
                ordered.append(ix)
    for ix in output:
        if ix not in seen:
            seen.add(ix)
            ordered.append(ix)

    sym = {ix: ctg.get_symbol(i) for i, ix in enumerate(ordered)}
    s_inputs = [tuple(sym[ix] for ix in term) for term in inputs]
    s_output = tuple(sym[ix] for ix in output)
    s_sd = {sym[ix]: int(size_dict[ix]) for ix in ordered}
    return s_inputs, s_output, s_sd


def to_cotengra_tree(
    inputs: Sequence[Collection[Any]],
    output: Collection[Any],
    size_dict: Mapping[Any, int],
    *,
    mode: Mode = "1shot",
    variant: Variant = "compact",
    time_budget_ms: float | None = None,
    polish_k: int | None = None,
    seed: int = DEFAULT_SEED,
    backend: Backend = "auto",
    weights: Sequence[float] | None = None,
) -> Any:
    """Build a ``cotengra.ContractionTree`` initialized by einpath."""
    ctg = _import_cotengra()
    path = find_path(
        inputs,
        output,
        size_dict,
        mode=mode,
        variant=variant,
        time_budget_ms=time_budget_ms,
        polish_k=polish_k,
        seed=seed,
        backend=backend,
        weights=weights,
    )
    return ctg.ContractionTree.from_path(inputs, output, size_dict, path=path)


def cotengra_reconfigure(
    inputs: Sequence[Collection[Any]],
    output: Collection[Any],
    size_dict: Mapping[Any, int],
    *,
    subtree_size: int = 8,
    mode: Mode = "1shot",
    variant: Variant = "compact",
    time_budget_ms: float | None = None,
    polish_k: int | None = None,
    seed: int = DEFAULT_SEED,
    backend: Backend = "auto",
    weights: Sequence[float] | None = None,
    reconf_opts: Mapping[str, Any] | None = None,
) -> Any:
    """Initialize a ``cotengra.ContractionTree`` with einpath and polish via subtree reconfiguration.

    Automatically handles arbitrary non-single-character index labels by temporarily mapping to
    single-character Unicode symbols for cotengra's Rust/C++ reconfigurator and rebuilding the
    final tree with the caller's original index labels.
    """
    ctg = _import_cotengra()
    path = find_path(
        inputs,
        output,
        size_dict,
        mode=mode,
        variant=variant,
        time_budget_ms=time_budget_ms,
        polish_k=polish_k,
        seed=seed,
        backend=backend,
        weights=weights,
    )
    kwargs: dict[str, Any] = {"subtree_size": subtree_size}
    if reconf_opts:
        kwargs.update(reconf_opts)

    if _needs_symbol_remap(inputs, output):
        s_inputs, s_output, s_sd = _to_single_char_symbols(ctg, inputs, output, size_dict)
        tree_sym = ctg.ContractionTree.from_path(s_inputs, s_output, s_sd, path=path)
        tree_sym = tree_sym.subtree_reconfigure(**kwargs)
        return ctg.ContractionTree.from_path(inputs, output, size_dict, path=tree_sym.get_path())

    tree = ctg.ContractionTree.from_path(inputs, output, size_dict, path=path)
    return tree.subtree_reconfigure(**kwargs)


__all__ = ["cotengra_reconfigure", "to_cotengra_tree"]
