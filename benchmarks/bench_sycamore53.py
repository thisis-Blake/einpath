#!/usr/bin/env python3
"""Reproducible Google Sycamore-53 (m = 10, 12, 14, 16, 18, 20) benchmark suite.

Evaluates einpath (raw_1shot, default 1shot, fast 50ms, balanced 250ms, 1shot + cotengra k=8,
and the 24-feature CMA-ES linear control) against opt_einsum and cotengra on the public
53-qubit pABCDCDAB quantum circuits (unsliced + 2^28 GPU memory-constrained slicing).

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
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bench_utils import (
    Network,
    paired_compare,
    run_ctg_eval,
    run_einpath_eval,
    run_einpath_plus_k8,
    run_oe_eval,
    run_slice_and_reconf,
    run_slice_finder,
)

CIRCUIT_URL = (
    "https://raw.githubusercontent.com/Xenon-zhao/"
    "Leapfroggine-Sycamore-53-qubit-RCS/master/circuit_n53_m20_s0_e0_pABCDCDAB.py"
)
CIRCUIT_SHA256 = "560a0bfb071a7299f69d220e3a28f29f6a98480d91bcd1fc0cb7d99e78866359"


def parse_sycamore53_cycles(cirq_path: Path) -> list[list[tuple[int, int]]]:
    """Parse exact 53-qubit GridQubit coordinates and 20 two-qubit FSimGate cycles."""
    src = cirq_path.read_text(encoding="utf-8")
    qubits = [
        (int(r), int(c))
        for r, c in re.findall(r"cirq\.GridQubit\((\d+),\s*(\d+)\)", src.split("CIRCUIT")[0])
    ]
    if len(qubits) != 53 or len(set(qubits)) != 53:
        raise ValueError(f"Expected 53 unique Sycamore qubits, found {len(set(qubits))}")
    q_to_id = {q: i for i, q in enumerate(qubits)}

    cycles: list[list[tuple[int, int]]] = []
    for mtxt in src.split("cirq.Moment(")[1:]:
        pairs = re.findall(
            r"FSimGate\([^)]*\)\.on\(\s*cirq\.GridQubit\((\d+),\s*(\d+)\),\s*"
            r"cirq\.GridQubit\((\d+),\s*(\d+)\)",
            mtxt,
        )
        if pairs:
            cycles.append(
                [(q_to_id[(int(a), int(b))], q_to_id[(int(c), int(d))]) for a, b, c, d in pairs]
            )
    if len(cycles) != 20:
        raise ValueError(f"Expected 20 two-qubit cycles, found {len(cycles)}")
    return cycles


def build_sycamore53_network(
    two_q_cycles: Sequence[Sequence[tuple[int, int]]],
    m_cycles: int,
) -> Network:
    """Build exact closed-amplitude Sycamore-53 tensor network with rank<=2 boundary absorption."""
    wire: list[str | None] = [None] * 53
    counter = 0
    raw_tensors: list[list[str]] = []
    for cyc in range(m_cycles):
        for u, v in two_q_cycles[cyc]:
            legs: list[str] = []
            if wire[u] is not None:
                legs.append(wire[u])
            if wire[v] is not None:
                legs.append(wire[v])
            nu = f"w{counter}"
            counter += 1
            nv = f"w{counter}"
            counter += 1
            wire[u] = nu
            wire[v] = nv
            legs.extend((nu, nv))
            raw_tensors.append(legs)

    final_wires = {w for w in wire if w is not None}
    tensors = [tuple(ix for ix in legs if ix not in final_wires) for legs in raw_tensors]
    tensors = [t for t in tensors if t]

    # Standard rank<=2 simplification applied identically before every solver.
    tlist: list[set[str] | None] = [set(t) for t in tensors]
    changed = True
    while changed:
        changed = False
        for i in range(len(tlist)):
            ti = tlist[i]
            if ti is None or len(ti) > 2:
                continue
            if len(ti) == 0:
                tlist[i] = None
                changed = True
                continue
            nbrs: list[tuple[int, int, set[str]]] = []
            for j, tj in enumerate(tlist):
                if j == i or tj is None:
                    continue
                sh = ti & tj
                if sh:
                    nbrs.append((len(tj), j, sh))
            if not nbrs:
                continue
            nbrs.sort()
            _, j, sh = nbrs[0]
            tj = tlist[j]
            assert tj is not None
            new_legs = ti | tj
            for ix in list(sh):
                cnt = sum(1 for tk in tlist if tk is not None and ix in tk)
                if cnt == 2:
                    new_legs.discard(ix)
            tlist[j] = new_legs
            tlist[i] = None
            changed = True
            break

    final_tensors = tuple(tuple(sorted(t)) for t in tlist if t is not None and len(t) > 0)
    sd = {ix: 2 for t in final_tensors for ix in t}
    return Network(
        graph_id=f"sycamore53_m{m_cycles}",
        family="sycamore53",
        subfamily=f"n53_m{m_cycles}_pABCDCDAB",
        inputs=final_tensors,
        output=(),
        size_dict=sd,
    )


def resolve_circuit_file(circuit_file: Path | None, data_dir: Path | None, download: bool) -> Path:
    if circuit_file is not None:
        return circuit_file
    if data_dir is not None:
        candidate = data_dir / "sycamore53" / "circuit_n53_m20_s0_e0_pABCDCDAB.py"
        if candidate.is_file():
            return candidate
        direct = data_dir / "circuit_n53_m20_s0_e0_pABCDCDAB.py"
        if direct.is_file():
            return direct
        if download:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(CIRCUIT_URL, candidate)
            return candidate
        raise FileNotFoundError(
            f"Sycamore-53 circuit file not found under {data_dir}; pass --download to fetch it"
        )
    raise ValueError("Provide either --circuit-file or --data-dir")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sycamore-53 (m=10..20) contraction benchmark.")
    parser.add_argument("--circuit-file", type=Path, default=None, help="Path to circuit_n53_m20_s0_e0_pABCDCDAB.py")
    parser.add_argument("--data-dir", type=Path, default=None, help="Benchmark datasets directory")
    parser.add_argument("--download", action="store_true", help="Download circuit file if missing")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    cpath = resolve_circuit_file(args.circuit_file, args.data_dir, args.download)
    sha = hashlib.sha256(cpath.read_bytes()).hexdigest()
    if sha != CIRCUIT_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {cpath}: got {sha}, expected {CIRCUIT_SHA256}")

    two_q = parse_sycamore53_cycles(cpath)
    cycles = (10, 12, 14, 16, 18, 20)
    nets = [build_sycamore53_network(two_q, m) for m in cycles]

    print(f"=== SYCAMORE-53 BENCHMARK (m={cycles}, sha256={sha[:12]}) ===", flush=True)
    for g in nets:
        print(f"  {g.graph_id:16s}: N={g.n_tensors:3d} tensors, M={g.n_indices:3d} indices", flush=True)

    methods: dict[str, list[dict[str, Any]]] = {}
    trees: dict[str, list[Any]] = {}

    def _run(name: str, fn: Any, *, keep_trees: bool = False) -> None:
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        tr_list: list[Any] = []
        for idx, net in enumerate(nets):
            rec, tr = fn(idx, net)
            rows.append(rec)
            if keep_trees:
                tr_list.append(tr)
        dt = time.perf_counter() - t0
        methods[name] = rows
        if keep_trees:
            trees[name] = tr_list
        ml10 = sum(r["log10_flops"] for r in rows) / len(rows)
        mpk = sum(r["log2_peak"] for r in rows) / len(rows)
        mms = sum(r["wall_ms"] for r in rows) / len(rows)
        m20 = rows[-1]
        print(
            f"  {name:24s} | mean_l10={ml10:7.4f} | mean_pk={mpk:5.2f} | "
            f"m20={m20['log10_flops']:6.3f} (pk={m20['log2_peak']:2.0f}) | ms={mms:7.1f} | {dt:5.1f}s",
            flush=True,
        )

    print("\n--- Unsliced Contraction ---", flush=True)
    _run("einpath_raw_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="compact", seed=20261223 + i * 97), keep_trees=True)
    _run("einpath_1shot", lambda i, g: run_einpath_eval(g, mode="1shot", variant="compact", seed=20261223 + i * 97), keep_trees=True)
    _run("einpath_fast", lambda i, g: run_einpath_eval(g, mode="fast", variant="compact", seed=20261223 + i * 97), keep_trees=True)
    _run("einpath_balanced", lambda i, g: run_einpath_eval(g, mode="balanced", variant="compact", seed=20261223 + i * 97), keep_trees=True)
    _run("einpath_raw_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="raw_1shot", variant="compact", subtree_size=8, seed=20261223 + i * 97), keep_trees=True)
    _run("einpath_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="1shot", variant="compact", subtree_size=8, seed=20261223 + i * 97), keep_trees=True)

    _run("linear_raw_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="linear", seed=20261223 + i * 97), keep_trees=True)
    _run("linear_fast", lambda i, g: run_einpath_eval(g, mode="fast", variant="linear", seed=20261223 + i * 97), keep_trees=True)
    _run("linear_raw_1shot_k8", lambda i, g: run_einpath_plus_k8(g, mode="raw_1shot", variant="linear", subtree_size=8, seed=20261223 + i * 97), keep_trees=True)

    _run("oe_greedy", lambda _i, g: run_oe_eval(g, optimize="greedy"))
    _run("oe_rg_50ms", lambda _i, g: run_oe_eval(g, optimize="rg_timed", max_time_s=0.05))
    _run("oe_rg_250ms", lambda _i, g: run_oe_eval(g, optimize="rg_timed", max_time_s=0.25))

    _run("ctg_greedy_1", lambda _i, g: run_ctg_eval(g, methods=["greedy"], max_repeats=1))
    _run("ctg_hyper_50ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=0.05, reconf_subtree_size=6))
    _run("ctg_hyper_250ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=0.25, reconf_subtree_size=6), keep_trees=True)
    _run("ctg_hyper_2000ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=2.0, reconf_subtree_size=8), keep_trees=True)

    print("\n--- 2^28 GPU Memory-Constrained Slicing (Pure SliceFinder) ---", flush=True)
    slicing_2p28: dict[str, list[dict[str, Any]]] = {}
    slice_targets = [
        "einpath_raw_1shot",
        "einpath_1shot",
        "einpath_balanced",
        "einpath_raw_1shot_k8",
        "einpath_1shot_k8",
        "linear_raw_1shot_k8",
        "ctg_hyper_250ms",
        "ctg_hyper_2000ms",
    ]
    for mname in slice_targets:
        srows = []
        for g, tr in zip(nets, trees[mname], strict=True):
            sl = run_slice_finder(tr, target_size=2**28, max_repeats=16, seed=42)
            assert sl["constraint_met"], f"SliceFinder failed 2^28 target on {mname} {g.graph_id}"
            sl["graph_id"] = g.graph_id
            srows.append(sl)
        slicing_2p28[mname] = srows
        mean_sl = sum(r["sliced_log10_flops"] for r in srows) / len(srows)
        m20_sl = srows[-1]["sliced_log10_flops"]
        print(f"  {mname:24s} | mean_sl28_l10={mean_sl:7.4f} | m20_sl28={m20_sl:6.3f}", flush=True)

    print("\n--- 2^28 Interleaved slice_and_reconfigure ---", flush=True)
    slice_reconf_2p28: dict[str, list[dict[str, Any]]] = {}
    for mname in ("einpath_1shot", "einpath_1shot_k8", "ctg_hyper_2000ms"):
        srows = []
        for g, tr in zip(nets, trees[mname], strict=True):
            sl = run_slice_and_reconf(tr, target_size=2**28, step_size=4, max_repeats=4, subtree_size=8, maxiter=64)
            assert sl["constraint_met"]
            sl["graph_id"] = g.graph_id
            srows.append(sl)
        slice_reconf_2p28[mname] = srows
        mean_sl = sum(r["sliced_log10_flops"] for r in srows) / len(srows)
        m20_sl = srows[-1]["sliced_log10_flops"]
        print(f"  {mname:24s} | mean_sr28_l10={mean_sl:7.4f} | m20_sr28={m20_sl:6.3f}", flush=True)

    pairs = [
        ("einpath_1shot", "oe_greedy"),
        ("einpath_1shot", "ctg_greedy_1"),
        ("einpath_raw_1shot", "linear_raw_1shot"),
        ("einpath_fast", "linear_fast"),
        ("einpath_fast", "oe_rg_50ms"),
        ("einpath_fast", "ctg_hyper_50ms"),
        ("einpath_balanced", "ctg_hyper_250ms"),
        ("einpath_1shot_k8", "ctg_hyper_2000ms"),
        ("einpath_raw_1shot_k8", "ctg_hyper_2000ms"),
        ("einpath_raw_1shot_k8", "linear_raw_1shot_k8"),
    ]
    comparisons: dict[str, Any] = {}
    print("\n=== PAIRED COMPARISONS (n=6, 10k paired bootstrap) ===", flush=True)
    for idx, (ca, cb) in enumerate(pairs):
        comp = paired_compare(methods[ca], methods[cb], seed=20261223 + idx * 13)
        comparisons[f"{ca}_vs_{cb}"] = comp
        print(
            f"  {ca:20s} vs {cb:18s} | {comp['geom_speedup']:9.2f}x "
            f"W/T/L={comp['wins']}/{comp['ties']}/{comp['losses']} | "
            f"dPk={comp['mean_dpeak']:+5.2f} | ms={comp['cand_mean_ms']:6.1f} vs {comp['base_mean_ms']:6.1f}",
            flush=True,
        )

    sl_comparisons: dict[str, Any] = {}
    for idx, (ca, cb) in enumerate([
        ("einpath_1shot_k8", "ctg_hyper_2000ms"),
        ("einpath_raw_1shot_k8", "ctg_hyper_2000ms"),
        ("einpath_1shot_k8", "linear_raw_1shot_k8"),
    ]):
        comp = paired_compare(
            slicing_2p28[ca],
            slicing_2p28[cb],
            metric_key="sliced_log10_flops",
            peak_key="sliced_log2_peak",
            seed=20261223 + 500 + idx * 13,
        )
        sl_comparisons[f"{ca}_vs_{cb}"] = comp
        print(
            f"  [2^28 SliceFinder] {ca:20s} vs {cb:18s} | {comp['geom_speedup']:7.2f}x "
            f"W/T/L={comp['wins']}/{comp['ties']}/{comp['losses']}",
            flush=True,
        )

    payload = {
        "suite": "sycamore53",
        "cycles": list(cycles),
        "circuit_sha256": sha,
        "n_trees_verified": sum(len(v) for v in methods.values()),
        "methods": methods,
        "slicing_pure_2p28": slicing_2p28,
        "slicing_reconf_2p28": slice_reconf_2p28,
        "comparisons": comparisons,
        "slicing_comparisons_2p28": sl_comparisons,
        "total_wall_s": time.perf_counter() - t_start,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved verified results ({payload['n_trees_verified']} trees) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
