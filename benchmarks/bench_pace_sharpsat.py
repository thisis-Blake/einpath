#!/usr/bin/env python3
"""Reproducible PACE 2017 (n=26) & #SAT / Model Counting (n=24) benchmark suite.

Compares einpath (raw_1shot, default 1shot, fast 50ms, balanced 250ms, 1shot + cotengra k=8,
and the 24-feature CMA-ES linear control) against opt_einsum, cotengra, MinFill, and MinFill+k=8.
Verifies 100% of trees via Python big-int + cotengra + 3-axiom tree-decomposition validation.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import lzma
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bench_utils import (
    Network,
    linear_to_ssa,
    paired_compare,
    run_ctg_eval,
    run_einpath_eval,
    run_einpath_plus_k8,
    run_minfill_eval,
    run_oe_eval,
    to_single_char_einsum,
    verify_full,
)


def parse_pace_gr(text: str) -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("c", "p")):
            continue
        parts = s.split()
        if len(parts) >= 2:
            u, v = int(parts[0]), int(parts[1])
            if u != v:
                edges.add((u, v) if u < v else (v, u))
    return sorted(edges)


def load_pace2017(data_dir: Path) -> tuple[list[Network], list[dict[str, Any]]]:
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["suite2_pace2017"]["instances"]
    nets: list[Network] = []
    for entry in entries:
        raw = (data_dir / "pace2017" / "selected" / entry["filename"]).read_bytes()
        txt = lzma.decompress(raw).decode("utf-8", errors="replace")
        edges = parse_pace_gr(txt)
        inputs = tuple((f"v{u}", f"v{v}") for u, v in edges)
        sd = {ix: 2 for legs in inputs for ix in legs}
        nets.append(Network(entry["graph_id"], "pace2017", entry["track"], inputs, (), sd))
    return nets, entries


def parse_dimacs_cnf(text: str) -> list[tuple[int, ...]]:
    clauses: list[tuple[int, ...]] = []
    cur: list[int] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("c", "p", "%")):
            continue
        for tok in s.split():
            if tok == "0":
                if cur:
                    clauses.append(tuple(sorted(set(cur))))
                    cur = []
            else:
                v = abs(int(tok))
                if v > 0:
                    cur.append(v)
    if cur:
        clauses.append(tuple(sorted(set(cur))))
    return clauses


def load_sharpsat(data_dir: Path) -> tuple[list[Network], list[dict[str, Any]]]:
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    subdir = manifest["suite3_sharpsat_mcc"]["data_subdir"]
    entries = manifest["suite3_sharpsat_mcc"]["instances"]
    nets: list[Network] = []
    for entry in entries:
        p = data_dir / subdir / entry["filename"]
        raw = p.read_bytes()
        txt = (
            lzma.decompress(raw).decode("utf-8", errors="replace")
            if entry["filename"].endswith(".xz")
            else raw.decode("utf-8", errors="replace")
        )
        clauses = parse_dimacs_cnf(txt)
        cur = [tuple(f"x{v}" for v in cl) for cl in clauses if cl]
        changed = True
        while changed:
            changed = False
            deg = Counter(ix for legs in cur for ix in legs)
            d1 = {ix for ix, c in deg.items() if c <= 1}
            if d1:
                cur = [tuple(ix for ix in legs if ix not in d1) for legs in cur]
                cur = [legs for legs in cur if legs]
                changed = True
        sd = {ix: 2 for legs in cur for ix in legs}
        nets.append(Network(entry["graph_id"], "sharpsat", entry["domain"], tuple(cur), (), sd))
    return nets, entries


def _run_oe_greedy_k8(net: Network) -> tuple[dict[str, Any], Any]:
    import opt_einsum as oe

    eq, shapes, _, _, _ = to_single_char_einsum(net)
    t0 = time.perf_counter()
    lin_oe, _ = oe.contract_path(eq, *shapes, shapes=True, optimize="greedy")
    init_ms = (time.perf_counter() - t0) * 1000.0
    ssa_oe = linear_to_ssa(net.n_tensors, lin_oe)
    _, tr_init = verify_full(net, ssa_oe, check_td=False)
    t1 = time.perf_counter()
    tr_r = tr_init.subtree_reconfigure(subtree_size=8)
    reconf_ms = (time.perf_counter() - t1) * 1000.0
    ssa_r = linear_to_ssa(net.n_tensors, tr_r.get_path())
    rec, tr = verify_full(net, ssa_r, check_td=True)
    rec.update({"wall_ms": init_ms + reconf_ms, "restarts": 1})
    return rec, tr


def run_suite(
    title: str,
    nets: list[Network],
    meta_list: list[dict[str, Any]],
    *,
    check_opt_tw: bool,
) -> dict[str, Any]:
    opt_tw_map = {m["graph_id"]: m.get("optimal_tw") for m in meta_list}
    methods: dict[str, list[dict[str, Any]]] = {}

    print(f"\n=== {title} (n={len(nets)}) ===", flush=True)

    def _run(name: str, fn: Any) -> None:
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for idx, net in enumerate(nets):
            rec, _ = fn(idx, net)
            opt_tw = opt_tw_map.get(net.graph_id)
            rec["optimal_tw"] = opt_tw
            if check_opt_tw and opt_tw is not None and rec["treewidth_ub"] < opt_tw:
                raise RuntimeError(f"IMPOSSIBLE tw_ub < opt_tw on {net.graph_id} ({name})")
            rows.append(rec)
        dt = time.perf_counter() - t0
        methods[name] = rows
        ml10 = sum(r["log10_flops"] for r in rows) / len(rows)
        mpk = sum(r["log2_peak"] for r in rows) / len(rows)
        mtw = sum(r["treewidth_ub"] for r in rows) / len(rows)
        mms = sum(r["wall_ms"] for r in rows) / len(rows)
        ex_str = ""
        if check_opt_tw:
            ex = [r for r in rows if r.get("optimal_tw") is not None]
            gap = sum(r["treewidth_ub"] - r["optimal_tw"] for r in ex) / len(ex)
            hits = sum(1 for r in ex if r["treewidth_ub"] == r["optimal_tw"])
            ex_str = f" | ex_gap=+{gap:.2f} ({hits}/{len(ex)})"
        print(
            f"  {name:22s} | l10={ml10:7.4f} | pk={mpk:5.2f} | tw={mtw:5.2f}{ex_str} | ms={mms:6.1f} | {dt:5.1f}s",
            flush=True,
        )

    _run("einpath_raw_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="compact", seed=20261223 + i * 97, check_td=True))
    _run("einpath_1shot", lambda i, g: run_einpath_eval(g, mode="1shot", variant="compact", seed=20261223 + i * 97, check_td=True))
    _run("einpath_fast", lambda i, g: run_einpath_eval(g, mode="fast", variant="compact", seed=20261223 + i * 97, check_td=True))
    _run("einpath_balanced", lambda i, g: run_einpath_eval(g, mode="balanced", variant="compact", seed=20261223 + i * 97, check_td=True))
    _run("einpath_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="1shot", variant="compact", subtree_size=8, seed=20261223 + i * 97, check_td=True))
    # v0.2 opt-in rules with the six exact MinFill / min-degree features
    _run("unified_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="1shot", variant="unified", subtree_size=8, seed=20261223 + i * 97, check_td=True))
    _run("linear30_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="1shot", variant="linear30", subtree_size=8, seed=20261223 + i * 97, check_td=True))

    _run("linear_raw_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="linear", seed=20261223 + i * 97, check_td=True))
    _run("linear_fast", lambda i, g: run_einpath_eval(g, mode="fast", variant="linear", seed=20261223 + i * 97, check_td=True))
    _run("linear_balanced", lambda i, g: run_einpath_eval(g, mode="balanced", variant="linear", seed=20261223 + i * 97, check_td=True))

    _run("oe_greedy", lambda _i, g: run_oe_eval(g, optimize="greedy", check_td=True))
    _run("oe_greedy_k8", lambda _i, g: _run_oe_greedy_k8(g))
    _run("minfill", lambda _i, g: run_minfill_eval(g, k8_reconf=False, check_td=True))
    _run("minfill_k8", lambda _i, g: run_minfill_eval(g, k8_reconf=True, check_td=True))
    _run("ctg_hyper_250ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=0.25, reconf_subtree_size=6, check_td=True))
    _run("ctg_hyper_2000ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=2.0, reconf_subtree_size=8, check_td=True))

    pairs = [
        ("einpath_1shot", "oe_greedy"),
        ("einpath_raw_1shot", "linear_raw_1shot"),
        ("einpath_fast", "linear_fast"),
        ("einpath_balanced", "linear_balanced"),
        ("einpath_balanced", "ctg_hyper_250ms"),
        ("einpath_balanced", "ctg_hyper_2000ms"),
        ("einpath_1shot_k8", "oe_greedy_k8"),
        ("einpath_1shot_k8", "ctg_hyper_250ms"),
        ("einpath_1shot_k8", "ctg_hyper_2000ms"),
        ("einpath_1shot_k8", "minfill_k8"),
        ("minfill_k8", "ctg_hyper_2000ms"),
        ("unified_1shot_k8", "minfill_k8"),
        ("linear30_1shot_k8", "minfill_k8"),
    ]
    comparisons: dict[str, Any] = {}
    print(f"\n--- Paired Bootstrap Comparisons ({title}, 10k resamples) ---", flush=True)
    for idx, (ca, cb) in enumerate(pairs):
        comp = paired_compare(methods[ca], methods[cb], seed=20261223 + idx * 31)
        comparisons[f"{ca}_vs_{cb}"] = comp
        print(
            f"  {ca:18s} vs {cb:18s} | {comp['geom_speedup']:6.2f}x "
            f"p={comp['p_2s_flops']:.4f} W/T/L={comp['wins']:2d}/{comp['ties']:2d}/{comp['losses']:2d} | "
            f"dTW={comp['mean_dtw_ub']:+5.2f} | ms={comp['cand_mean_ms']:6.1f} vs {comp['base_mean_ms']:6.1f}",
            flush=True,
        )

    return {
        "n_graphs": len(nets),
        "n_trees_verified": sum(len(v) for v in methods.values()),
        "methods": methods,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PACE 2017 & #SAT contraction benchmarks.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing dataset_manifest.json, pace2017/, sharpsat_mcc/")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    pace_nets, pace_meta = load_pace2017(args.data_dir)
    pace_res = run_suite("PACE 2017 TREEWIDTH", pace_nets, pace_meta, check_opt_tw=True)

    sat_nets, sat_meta = load_sharpsat(args.data_dir)
    sat_res = run_suite("#SAT / MODEL COUNTING", sat_nets, sat_meta, check_opt_tw=False)

    payload = {
        "suite2_pace2017": pace_res,
        "suite3_sharpsat": sat_res,
        "total_trees_verified": pace_res["n_trees_verified"] + sat_res["n_trees_verified"],
        "total_wall_s": time.perf_counter() - t_start,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved verified results ({payload['total_trees_verified']} trees) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
