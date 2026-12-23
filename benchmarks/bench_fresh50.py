#!/usr/bin/env python3
"""Deterministic 50-graph unseen validation benchmark (zero external downloads).

Generates 50 diverse networks with seed 20261224 across 5 distinct regimes:
  1. 10 small random graphs (24-36 tensors)
  2. 10 medium random regular graphs (50-90 tensors)
  3. 10 2D/3D lattice & brickwall quantum circuits (40-120 tensors)
  4. 10 heterogeneous ML / Tucker / Transformer networks (16-48 tensors, dims 8-512)
  5. 10 sparse hypergraphs (60-150 tensors, degree 3-5 hyperedges)

Compares einpath (raw_1shot, default 1shot with k=5 polish, fast 50ms, balanced 250ms,
and the 24-feature linear control) against opt_einsum and cotengra with 10,000-resample
paired bootstrap confidence intervals and 100% big-int + cotengra tree verification.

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
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bench_utils import (
    Network,
    paired_compare,
    run_ctg_eval,
    run_einpath_eval,
    run_oe_eval,
)


def _make_network(
    graph_id: str,
    family: str,
    subfamily: str,
    raw_inputs: list[list[str]],
    raw_output: list[str],
    size_dict: dict[str, int],
) -> Network:
    out_set = set(raw_output)
    cur = [list(dict.fromkeys(legs)) for legs in raw_inputs if legs]
    # Strip any accidental dangling degree-1 non-output indices so every contracted index has degree >= 2.
    changed = True
    while changed:
        changed = False
        counts: dict[str, int] = {}
        for legs in cur:
            for ix in legs:
                counts[ix] = counts.get(ix, 0) + 1
        d1 = {ix for ix, c in counts.items() if c <= 1 and ix not in out_set}
        if d1:
            cur = [[ix for ix in legs if ix not in d1] for legs in cur]
            cur = [legs for legs in cur if legs]
            changed = True
    clean_in = tuple(tuple(legs) for legs in cur)
    used = {ix for legs in clean_in for ix in legs}
    clean_out = tuple(dict.fromkeys(ix for ix in raw_output if ix in used))
    clean_sd = {ix: int(size_dict[ix]) for ix in sorted(used)}
    return Network(graph_id, family, subfamily, clean_in, clean_out, clean_sd)


def _gen_small_random(rng: random.Random, idx: int) -> Network:
    """Small random sparse networks (24-36 tensors), testing the small-graph regime."""
    n = rng.randint(24, 36)
    avg_deg = rng.choice([2.6, 3.0, 3.4, 3.8])
    n_edges = max(n, round(n * avg_deg / 2.0))
    legs: list[list[str]] = [[] for _ in range(n)]
    sd: dict[str, int] = {}
    # Spanning tree first so the graph is connected
    perm = list(range(n))
    rng.shuffle(perm)
    ec = 0
    for i in range(1, n):
        u = perm[i]
        v = perm[rng.randrange(0, i)]
        ix = f"e{ec}"
        ec += 1
        legs[u].append(ix)
        legs[v].append(ix)
        sd[ix] = rng.choice([2, 2, 3, 4])
    seen = {
        tuple(sorted((u, v)))
        for e_name in sd
        for u in range(n)
        for v in range(u + 1, n)
        if e_name in legs[u] and e_name in legs[v]
    }
    while ec < n_edges:
        u, v = rng.sample(range(n), 2)
        pair = (u, v) if u < v else (v, u)
        if pair in seen:
            continue
        seen.add(pair)
        ix = f"e{ec}"
        ec += 1
        legs[u].append(ix)
        legs[v].append(ix)
        sd[ix] = rng.choice([2, 2, 3, 4])
    # Add 2-4 open output legs on half the instances
    out: list[str] = []
    if idx % 2 == 1:
        for k, u in enumerate(rng.sample(range(n), rng.randint(2, 4))):
            ox = f"o{k}"
            legs[u].append(ox)
            sd[ox] = rng.choice([2, 3])
            out.append(ox)
    return _make_network(f"fresh_small_rand_{idx:02d}", "small_random", f"n{n}", legs, out, sd)


def _gen_medium_regular(rng: random.Random, idx: int) -> Network:
    """Medium random regular-like graphs (50-90 tensors, degree 3-5)."""
    n = rng.randint(50, 90)
    deg = rng.choice([3, 3, 4, 4, 5])
    if (n * deg) % 2 == 1:
        n += 1
    # Configuration model with simple-edge cleanup
    stubs = [u for u in range(n) for _ in range(deg)]
    edges: set[tuple[int, int]] = set()
    for _ in range(8):
        rng.shuffle(stubs)
        cand: set[tuple[int, int]] = set()
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u != v:
                cand.add((u, v) if u < v else (v, u))
        if len(cand) >= (n * deg) // 2 - 4:
            edges = cand
            break
    # Ensure connectivity
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
    roots = sorted({_find(u) for u in range(n)})
    for i in range(len(roots) - 1):
        u, v = roots[i], roots[i + 1]
        edges.add((u, v) if u < v else (v, u))

    legs: list[list[str]] = [[] for _ in range(n)]
    sd: dict[str, int] = {}
    dim_pool = [2] if idx % 3 == 0 else [2, 2, 3]
    for e_i, (u, v) in enumerate(sorted(edges)):
        ix = f"r{e_i}"
        legs[u].append(ix)
        legs[v].append(ix)
        sd[ix] = rng.choice(dim_pool)
    out: list[str] = []
    if idx % 3 == 2:
        for k, u in enumerate(rng.sample(range(n), 3)):
            ox = f"o{k}"
            legs[u].append(ox)
            sd[ox] = 2
            out.append(ox)
    return _make_network(
        f"fresh_med_reg_{idx:02d}", "medium_regular", f"n{n}_d{deg}", legs, out, sd
    )


def _gen_lattice_or_circuit(rng: random.Random, idx: int) -> Network:
    """2D/3D lattices and brickwall quantum circuits (40-120 tensors)."""
    if idx < 5:
        # 2D/3D lattice (PEPS / Ising)
        if idx < 3:
            rows, cols = [(7, 7), (8, 9), (9, 10)][idx]
            periodic = idx == 1
            coords = [(r, c) for r in range(rows) for c in range(cols)]
            cid = {pt: i for i, pt in enumerate(coords)}
            legs: list[list[str]] = [[] for _ in coords]
            sd: dict[str, int] = {}
            ec = 0
            for r in range(rows):
                for c in range(cols):
                    u = cid[(r, c)]
                    if c + 1 < cols or periodic:
                        v = cid[(r, (c + 1) % cols)]
                        if u != v:
                            ix = f"h{ec}"
                            ec += 1
                            legs[u].append(ix)
                            legs[v].append(ix)
                            sd[ix] = rng.choice([2, 3]) if idx != 1 else 2
                    if r + 1 < rows or periodic:
                        v = cid[((r + 1) % rows, c)]
                        if u != v:
                            ix = f"v{ec}"
                            ec += 1
                            legs[u].append(ix)
                            legs[v].append(ix)
                            sd[ix] = rng.choice([2, 3]) if idx != 1 else 2
            sub = f"peps_{rows}x{cols}_{'per' if periodic else 'open'}"
            return _make_network(f"fresh_lat_circ_{idx:02d}", "lattice_circuit", sub, legs, [], sd)
        else:
            dims3 = [(4, 4, 3), (4, 5, 4)][idx - 3]
            periodic = idx == 4
            sx, sy, sz = dims3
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
                            elif periodic:
                                v = cid3[(nx % sx, ny % sy, nz % sz)]
                            else:
                                continue
                            if u != v:
                                ix = f"c{ec}"
                                ec += 1
                                legs[u].append(ix)
                                legs[v].append(ix)
                                sd[ix] = 2
            sub = f"ising_{sx}x{sy}x{sz}_{'per' if periodic else 'open'}"
            return _make_network(f"fresh_lat_circ_{idx:02d}", "lattice_circuit", sub, legs, [], sd)

    # Brickwall 2D quantum circuits (40-120 tensors)
    configs = [
        (4, 4, 7, 0),
        (4, 5, 8, 2),
        (5, 5, 7, 0),
        (5, 5, 9, 3),
        (4, 6, 8, 0),
    ]
    rows, cols, depth, n_open = configs[idx - 5]
    n_q = rows * cols
    edges_h = [((r * cols + c), (r * cols + c + 1)) for r in range(rows) for c in range(cols - 1)]
    edges_v = [((r * cols + c), ((r + 1) * cols + c)) for r in range(rows - 1) for c in range(cols)]
    patterns = [
        [e for e in edges_h if (e[0] % cols) % 2 == 0],
        [e for e in edges_h if (e[0] % cols) % 2 == 1],
        [e for e in edges_v if (e[0] // cols) % 2 == 0],
        [e for e in edges_v if (e[0] // cols) % 2 == 1],
    ]
    wires: list[str | None] = [None] * n_q
    wc = 0
    raw_tensors: list[list[str]] = []
    for lay in range(depth):
        pat = list(patterns[lay % 4])
        rng.shuffle(pat)
        for u, v in pat:
            t_legs: list[str] = []
            if wires[u] is not None:
                t_legs.append(wires[u])
            if wires[v] is not None:
                t_legs.append(wires[v])
            nu = f"w{wc}"
            wc += 1
            nv = f"w{wc}"
            wc += 1
            wires[u] = nu
            wires[v] = nv
            t_legs.extend((nu, nv))
            raw_tensors.append(t_legs)

    open_qubits = set(rng.sample(range(n_q), n_open)) if n_open > 0 else set()
    closed_final = {wires[q] for q in range(n_q) if wires[q] is not None and q not in open_qubits}
    open_final = [wires[q] for q in sorted(open_qubits) if wires[q] is not None]
    trimmed = [[ix for ix in t if ix not in closed_final] for t in raw_tensors]
    trimmed = [t for t in trimmed if len(t) >= 2]
    sd = {ix: 2 for t in trimmed for ix in t}
    sub = f"brickwall_{rows}x{cols}_d{depth}_op{n_open}"
    return _make_network(f"fresh_lat_circ_{idx:02d}", "lattice_circuit", sub, trimmed, open_final, sd)


def _gen_ml_tucker_transformer(rng: random.Random, idx: int) -> Network:
    """Heterogeneous ML / Tucker / Transformer networks (16-48 tensors, dims 8-512)."""
    sd: dict[str, int] = {}
    legs: list[list[str]] = []
    out: list[str] = []

    if idx < 4:
        # Factorized multi-head Transformer block chain (16-36 tensors)
        n_blocks = [3, 4, 5, 6][idx]
        d_model = rng.choice([64, 128, 256, 512])
        d_ff = rng.choice([128, 256, 512])
        d_k = rng.choice([16, 32, 64])
        n_heads = rng.choice([8, 12, 16])
        seq = rng.choice([16, 32, 64])
        cur_d = "d0"
        cur_s = "s0"
        sd[cur_d] = d_model
        sd[cur_s] = seq
        out.extend([cur_d, cur_s])
        for b in range(n_blocks):
            hd = f"h{b}"
            kd = f"k{b}"
            vd = f"v{b}"
            md = f"m{b}"
            ff = f"f{b}"
            ns = f"s{b + 1}"
            nd = f"d{b + 1}"
            sd[hd] = n_heads
            sd[kd] = d_k
            sd[vd] = d_k
            sd[md] = d_model
            sd[ff] = d_ff
            sd[ns] = seq
            sd[nd] = d_model
            # Q/K/V projections + attention score + output projection + 2-layer FFN
            legs.append([cur_s, cur_d, hd, kd])  # Q
            legs.append([ns, cur_d, hd, kd])  # K
            legs.append([ns, cur_d, hd, vd])  # V
            legs.append([hd, vd, md])  # W_O
            legs.append([md, ff])  # FFN1
            legs.append([ff, nd])  # FFN2
            cur_s, cur_d = ns, nd
        out.extend([cur_s, cur_d])
        return _make_network(
            f"fresh_ml_het_{idx:02d}", "ml_heterogeneous", f"xform_{n_blocks}blk", legs, out, sd
        )

    if idx < 7:
        # 2D Tucker factorized layer grid (20-36 tensors, heterogeneous ranks 8-256)
        rows, cols = [(4, 5), (5, 6), (6, 6)][idx - 4]
        cyclic = idx == 6
        cid = {(r, c): r * cols + c for r in range(rows) for c in range(cols)}
        legs = [[] for _ in range(rows * cols)]
        ec = 0
        for r in range(rows):
            for c in range(cols):
                u = cid[(r, c)]
                if c + 1 < cols or cyclic:
                    v = cid[(r, (c + 1) % cols)]
                    ix = f"th{ec}"
                    ec += 1
                    legs[u].append(ix)
                    legs[v].append(ix)
                    sd[ix] = rng.choice([8, 16, 32, 64])
                if r + 1 < rows:
                    v = cid[(r + 1, c)]
                    ix = f"tv{ec}"
                    ec += 1
                    legs[u].append(ix)
                    legs[v].append(ix)
                    sd[ix] = rng.choice([8, 16, 32, 128])
        # External feature modes on top/bottom boundary
        for c in range(cols):
            ox = f"feat{c}"
            legs[cid[(0, c)]].append(ox)
            sd[ox] = rng.choice([16, 32, 64])
            if c < 3:
                out.append(ox)
        return _make_network(
            f"fresh_ml_het_{idx:02d}", "ml_heterogeneous", f"tucker_{rows}x{cols}", legs, out, sd
        )

    # Stacked MPO/MPS tensor-train network with high-dim input/output modes (24-48 tensors)
    length = [8, 10, 12][idx - 7]
    layers = [3, 3, 4][idx - 7]
    legs = [[] for _ in range(length * layers)]
    ec = 0
    for lay in range(layers):
        for pos in range(length):
            u = lay * length + pos
            if pos + 1 < length:
                v = lay * length + pos + 1
                ix = f"mb{ec}"
                ec += 1
                legs[u].append(ix)
                legs[v].append(ix)
                sd[ix] = rng.choice([8, 16, 32, 64])
            if lay + 1 < layers:
                v = (lay + 1) * length + pos
                ix = f"mv{ec}"
                ec += 1
                legs[u].append(ix)
                legs[v].append(ix)
                sd[ix] = rng.choice([16, 32, 64, 128, 256])
    # Open input/output physical legs on a few sites
    for k, pos in enumerate([0, length // 2, length - 1]):
        ix = f"mo{k}"
        legs[pos].append(ix)
        sd[ix] = rng.choice([16, 32, 64])
        out.append(ix)
    return _make_network(
        f"fresh_ml_het_{idx:02d}", "ml_heterogeneous", f"mpo_{length}x{layers}", legs, out, sd
    )


def _gen_sparse_hypergraph(rng: random.Random, idx: int) -> Network:
    """Sparse hypergraphs (60-150 tensors, degree 3-5 hyperedges, community-structured)."""
    n = rng.randint(60, 150)
    n_blocks = max(3, n // 18)
    block_of = [i * n_blocks // n for i in range(n)]
    blocks: list[list[int]] = [[] for _ in range(n_blocks)]
    for u, b in enumerate(block_of):
        blocks[b].append(u)

    legs: list[list[str]] = [[] for _ in range(n)]
    sd: dict[str, int] = {}
    hc = 0

    # Local within-block hyperedges (degree 3-5)
    n_local = int(n * rng.uniform(0.75, 1.15))
    for _ in range(n_local):
        b = rng.randrange(n_blocks)
        k = rng.choice([3, 3, 4, 4, 5])
        if len(blocks[b]) < k:
            continue
        members = rng.sample(blocks[b], k)
        ix = f"hl{hc}"
        hc += 1
        for u in members:
            legs[u].append(ix)
        sd[ix] = rng.choice([2, 2, 2, 3])

    # Bridge hyperedges between neighboring blocks (ring + few random shortcuts)
    for b in range(n_blocks):
        b_next = (b + 1) % n_blocks
        for _ in range(rng.randint(2, 4)):
            k1 = rng.choice([1, 2])
            k2 = rng.choice([2, 3])
            members = rng.sample(blocks[b], min(k1, len(blocks[b]))) + rng.sample(
                blocks[b_next], min(k2, len(blocks[b_next]))
            )
            ix = f"hb{hc}"
            hc += 1
            for u in members:
                legs[u].append(ix)
            sd[ix] = rng.choice([2, 2, 3])

    # Ensure every tensor has >= 2 legs and graph is connected
    for u in range(n):
        if len(legs[u]) < 2:
            v = (u + 1) % n
            w = (u + 2) % n
            ix = f"hf{hc}"
            hc += 1
            for t in (u, v, w):
                legs[t].append(ix)
            sd[ix] = 2

    out: list[str] = []
    if idx % 2 == 0:
        for k, u in enumerate(rng.sample(range(n), 3)):
            ox = f"ho{k}"
            legs[u].append(ox)
            sd[ox] = 2
            out.append(ox)

    return _make_network(
        f"fresh_hyper_{idx:02d}", "sparse_hypergraph", f"n{n}_h{hc}", legs, out, sd
    )


def build_fresh50(seed: int = 20261224) -> list[Network]:
    """Generate all 50 unseen deterministic benchmark networks."""
    rng = random.Random(seed)
    nets: list[Network] = []
    for i in range(10):
        nets.append(_gen_small_random(rng, i))
    for i in range(10):
        nets.append(_gen_medium_regular(rng, i))
    for i in range(10):
        nets.append(_gen_lattice_or_circuit(rng, i))
    for i in range(10):
        nets.append(_gen_ml_tucker_transformer(rng, i))
    for i in range(10):
        nets.append(_gen_sparse_hypergraph(rng, i))
    return nets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 50-graph unseen einpath validation suite.")
    parser.add_argument("--seed", type=int, default=20261224, help="Generator seed (default: 20261224)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    nets = build_fresh50(seed=args.seed)
    print(f"=== FRESH-50 UNSEEN VALIDATION SUITE (n={len(nets)}, seed={args.seed}) ===", flush=True)
    for fam in ("small_random", "medium_regular", "lattice_circuit", "ml_heterogeneous", "sparse_hypergraph"):
        sub = [g for g in nets if g.family == fam]
        ns = [g.n_tensors for g in sub]
        ms = [g.n_indices for g in sub]
        print(f"  {fam:20s}: n={len(sub):2d} | tensors={min(ns):3d}..{max(ns):3d} | indices={min(ms):3d}..{max(ms):3d}", flush=True)

    methods: dict[str, list[dict[str, Any]]] = {}

    def _run(name: str, fn: Any) -> None:
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        for idx, net in enumerate(nets):
            rec, _ = fn(idx, net)
            rows.append(rec)
        dt = time.perf_counter() - t0
        methods[name] = rows
        ml10 = sum(r["log10_flops"] for r in rows) / len(rows)
        mpk = sum(r["log2_peak"] for r in rows) / len(rows)
        mms = sum(r["wall_ms"] for r in rows) / len(rows)
        print(
            f"  {name:22s} | mean_l10={ml10:7.4f} | mean_pk={mpk:6.2f} | mean_ms={mms:6.2f} | total={dt:5.1f}s",
            flush=True,
        )

    print("\n--- Running all solvers (100% big-int + cotengra tree verification) ---", flush=True)
    _run("einpath_raw_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="compact", seed=args.seed + i * 97))
    _run("einpath_1shot", lambda i, g: run_einpath_eval(g, mode="1shot", variant="compact", seed=args.seed + i * 97))
    _run("einpath_primary_1shot", lambda i, g: run_einpath_eval(g, mode="1shot", variant="primary", seed=args.seed + i * 97))
    _run("einpath_linear_1shot", lambda i, g: run_einpath_eval(g, mode="raw_1shot", variant="linear", seed=args.seed + i * 97))
    _run("einpath_fast", lambda i, g: run_einpath_eval(g, mode="fast", variant="compact", seed=args.seed + i * 97))
    _run("einpath_balanced", lambda i, g: run_einpath_eval(g, mode="balanced", variant="compact", seed=args.seed + i * 97))
    _run("oe_greedy", lambda _i, g: run_oe_eval(g, optimize="greedy"))
    _run("oe_auto", lambda _i, g: run_oe_eval(g, optimize="auto"))
    _run("oe_rg_50ms", lambda _i, g: run_oe_eval(g, optimize="rg_timed", max_time_s=0.05))
    _run("ctg_greedy_1", lambda _i, g: run_ctg_eval(g, methods=["greedy"], max_repeats=1))
    _run("ctg_hyper_50ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=0.05, reconf_subtree_size=6))
    _run("ctg_hyper_250ms", lambda _i, g: run_ctg_eval(g, methods=["greedy", "kahypar", "labels"], max_repeats=10_000, max_time_s=0.25, reconf_subtree_size=6))

    pairs = [
        ("einpath_1shot", "einpath_raw_1shot"),
        ("einpath_1shot", "einpath_linear_1shot"),
        ("einpath_1shot", "oe_greedy"),
        ("einpath_1shot", "oe_auto"),
        ("einpath_1shot", "ctg_greedy_1"),
        ("einpath_fast", "oe_rg_50ms"),
        ("einpath_fast", "ctg_hyper_50ms"),
        ("einpath_balanced", "ctg_hyper_250ms"),
        ("einpath_balanced", "einpath_fast"),
    ]
    comparisons: dict[str, Any] = {}
    print("\n=== PAIRED BOOTSTRAP COMPARISONS (n=50, 10k resamples) ===", flush=True)
    for idx, (ca, cb) in enumerate(pairs):
        comp = paired_compare(methods[ca], methods[cb], seed=args.seed + idx * 17)
        comparisons[f"{ca}_vs_{cb}"] = comp
        ci = comp["ci95_speedup"]
        print(
            f"  {ca:18s} vs {cb:18s} | {comp['geom_speedup']:7.2f}x [{ci[0]:5.2f}x, {ci[1]:6.2f}x] "
            f"p={comp['p_2s_flops']:.4f} W/T/L={comp['wins']:2d}/{comp['ties']:2d}/{comp['losses']:2d} | "
            f"dPk={comp['mean_dpeak']:+5.2f} | ms={comp['cand_mean_ms']:5.1f} vs {comp['base_mean_ms']:5.1f}",
            flush=True,
        )

    by_family: dict[str, Any] = {}
    print("\n=== PER-FAMILY BREAKDOWN (einpath_1shot vs oe_auto, einpath_fast vs ctg_hyper_50ms) ===", flush=True)
    for fam in ("small_random", "medium_regular", "lattice_circuit", "ml_heterogeneous", "sparse_hypergraph"):
        idx_f = [i for i, g in enumerate(nets) if g.family == fam]
        c_auto = paired_compare([methods["einpath_1shot"][i] for i in idx_f], [methods["oe_auto"][i] for i in idx_f], seed=args.seed + 101)
        c_raw = paired_compare([methods["einpath_raw_1shot"][i] for i in idx_f], [methods["oe_auto"][i] for i in idx_f], seed=args.seed + 102)
        c_ctg50 = paired_compare([methods["einpath_fast"][i] for i in idx_f], [methods["ctg_hyper_50ms"][i] for i in idx_f], seed=args.seed + 103)
        by_family[fam] = {
            "einpath_1shot_vs_oe_auto": c_auto,
            "einpath_raw_1shot_vs_oe_auto": c_raw,
            "einpath_fast_vs_ctg_hyper_50ms": c_ctg50,
        }
        print(
            f"  {fam:18s} | raw vs auto: {c_raw['geom_speedup']:6.2f}x (W/T/L={c_raw['wins']}/{c_raw['ties']}/{c_raw['losses']}) | "
            f"1shot(k5) vs auto: {c_auto['geom_speedup']:6.2f}x (W/T/L={c_auto['wins']}/{c_auto['ties']}/{c_auto['losses']}) | "
            f"fast50 vs ctg50: {c_ctg50['geom_speedup']:5.2f}x (W/T/L={c_ctg50['wins']}/{c_ctg50['ties']}/{c_ctg50['losses']})",
            flush=True,
        )

    payload = {
        "suite": "fresh50",
        "seed": args.seed,
        "n_graphs": len(nets),
        "n_trees_verified": sum(len(v) for v in methods.values()),
        "methods": methods,
        "comparisons": comparisons,
        "by_family": by_family,
        "total_wall_s": time.perf_counter() - t_start,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved verified results ({payload['n_trees_verified']} trees) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
