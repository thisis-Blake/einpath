"""Pure-Python fallback engine implementing the exact 30 features, rules, and subtree DP polish.

Works with zero C compiler and zero external packages. Uses Python's arbitrary-precision integer
bitmasks so hyperedge elimination and 1-hop lookahead stay exact and compact.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

from einpath._engine import (
    EINPATH_ERR_WORK_LIMIT,
    ERROR_NAMES,
    MAX_ADJ_PAIRS,
    MAX_PAIR_INCIDENCE,
    MAX_WORK_ESTIMATE,
    MODE_MULTISTART,
    MODE_SINGLE,
    RULE_COMPACT,
    RULE_LINEAR_X,
    RULE_PRIMARY,
    RULE_WEIGHT_COUNTS,
    EngineCapacityError,
)

LOG10_2 = 0.30102999566398119521
TOP_K_RESTARTS = 4
MAX_RECONF_K = 7
_MASK64 = (1 << 64) - 1


@dataclass
class FallbackOut:
    """Result struct mirroring ``EinpathOutC`` for the pure-Python backend."""

    restarts_run: int
    reconf_swaps: int
    log10_flops: float
    log2_peak: float
    log10_flops_raw: float
    log2_peak_raw: float
    wall_ms: float
    pairs_scored: int
    pairs_recomputed: int


class _SplitMix64:
    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def gumbel(self) -> float:
        u = ((self.next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0)
        if u < 1e-12:
            u = 1e-12
        elif u > 1.0 - 1e-12:
            u = 1.0 - 1e-12
        return -math.log(-math.log(u))


# libm exp2 (Python >= 3.11) matches the C engine bit-for-bit; ``2.0 ** d`` (pow) differs from exp2
# in the last ulp for ~0.1% of inputs, which could flip rare near-ties between backends.
_exp2 = getattr(math, "exp2", None) or (lambda x: 2.0**x)


def _log2_add(a: float, b: float) -> float:
    if a < -1e20:
        return b
    if b < -1e20:
        return a
    if a < b:
        a, b = b, a
    d = b - a
    if d < -60.0:
        return a
    return a + math.log2(1.0 + _exp2(d))


def _log2_add3(a: float, b: float, c: float) -> float:
    return _log2_add(_log2_add(a, b), c)


def _iter_bits(mask: int):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _mask_sum_log2(mask: int, idx_log2: Sequence[float], all_one: bool) -> float:
    if all_one:
        return float(mask.bit_count())
    total = 0.0
    while mask:
        lsb = mask & -mask
        total += idx_log2[lsb.bit_length() - 1]
        mask ^= lsb
    return total


def _precompute_rule_terms(
    rule_id: int,
    weights: Sequence[float] | None,
    feat: list[float],
) -> tuple[float, float, float]:
    if rule_id == RULE_COMPACT:
        topo = (
            1.5 * feat[11]
            + 0.4 * (feat[19] + feat[20])
            + 0.25 * feat[21]
            - 0.6 * feat[17]
        )
        denom = -0.989062 + feat[3]
        ratio = (4.8525 * feat[4]) / denom if denom != 0.0 else 0.0
        base = (
            0.2125 * feat[8]
            + 0.3 * feat[0]
            - 0.2 * feat[1]
            + 0.4 * feat[12]
            + (0.45 * feat[14]) / (2.0 + 0.15 * feat[1])
            - ratio
        )
        return base, topo, 0.0
    if rule_id == RULE_PRIMARY:
        g = 0.394708 / (0.733826 + 0.122134 * feat[1])
        spatial = feat[18] + feat[19] + feat[20] + feat[21] - feat[17]
        denom = 0.870349 + feat[3]
        ratio = (-0.712991 * (feat[4] + feat[5])) / denom if denom != 0.0 else 0.0
        f13_cap = feat[13] if feat[13] < 2.007878 else 2.007878
        base = (
            0.474217 * (feat[8] + feat[10] + feat[12] + feat[14] * g)
            + 0.282961 * feat[7]
            + 0.218841 * (feat[0] + feat[3])
            + 0.237928 * f13_cap
            - ratio
            - (1.88028 * feat[11]) * (1.054329 + 0.222533 * feat[19])
        )
        return base, spatial, g
    assert weights is not None
    s = weights[0] * feat[0]
    for k in range(1, 22):
        s += weights[k] * feat[k]
    if rule_id == RULE_LINEAR_X:
        for k in range(24, 30):
            s += weights[k] * feat[k]
    return s, 0.0, 0.0


def _eval_live_score(
    rule_id: int,
    weights: Sequence[float] | None,
    c0: float,
    c1: float,
    c2: float,
    log_out: float,
    cur_peak: float,
    prog_frac: float,
) -> float:
    pk = log_out - cur_peak
    if rule_id == RULE_COMPACT:
        s = c0 - (1.4 - 0.8 * prog_frac) * c1
        return s + 0.45 * (pk if pk > 0.0 else 0.0)
    if rule_id == RULE_PRIMARY:
        s = c0 - (0.617531 * (1.291816 - 0.690904 * prog_frac)) * c1
        s += 0.4 * (pk if pk > -0.5 else -0.5)
        return s + (0.2 * (pk if pk > 0.0 else 0.0)) * c2
    assert weights is not None
    return (c0 + weights[22] * pk) + weights[23] * prog_frac


_WORK_LIMIT_MESSAGE = f"einpath Python engine failed: {ERROR_NAMES[EINPATH_ERR_WORK_LIMIT]}"


def guard_work_estimate(n: int, m: int, nbrs: Sequence[Sequence[int]]) -> int:
    """Rollout work estimate of the engines' work guard (``guard_work_estimate`` in the C99 engine).

    ``nbrs[u]`` lists the distinct tensors that share an index with tensor ``u``. The C99 engine
    computes the same integer in 64-bit arithmetic, which cannot overflow at the engine limits.
    """
    nw = max(1, (m + 63) >> 6)
    ntw = max(1, (n + 63) >> 6)
    look = sum(len(row) ** 3 for row in nbrs)
    pairs = sum(len(row) for row in nbrs) // 2
    seen = [False] * n
    comp = 0
    for s in range(n):
        if seen[s]:
            continue
        comp += 1
        seen[s] = True
        stack = [s]
        while stack:
            u = stack.pop()
            for v in nbrs[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
    outer = comp * (comp - 1) * (comp - 2) // 6 if comp >= 3 else 0
    return look * max(1, nw // 8) + n * pairs + outer * (8 * nw + 2 * ntw + 64)


class _PrecompGraph:
    __slots__ = (
        "all_one",
        "axis_pos",
        "comm",
        "ctx_uniform_hyper",
        "init_adj",
        "init_deg",
        "init_legs",
        "init_log2_size",
        "m",
        "n",
        "output_mask",
        "periph",
        "x1",
        "x2",
    )

    def __init__(
        self,
        n_tensors: int,
        n_indices: int,
        tensor_ptr: Sequence[int],
        tensor_idx: Sequence[int],
        idx_log2: Sequence[float],
        idx_is_output: Sequence[int],
    ) -> None:
        n = n_tensors
        m = n_indices
        self.n = n
        self.m = m
        self.all_one = all(idx_log2[e] == 1.0 for e in range(m))

        output_mask = 0
        for e in range(m):
            if idx_is_output[e]:
                output_mask |= 1 << e
        self.output_mask = output_mask

        init_legs = [0] * n
        init_deg = [0] * m
        init_log2_size = [0.0] * n
        inc: list[list[int]] = [[] for _ in range(m)]
        for u in range(n):
            mask = 0
            for p in range(tensor_ptr[u], tensor_ptr[u + 1]):
                e = tensor_idx[p]
                if 0 <= e < m:
                    bit = 1 << e
                    if not (mask & bit):
                        mask |= bit
                        init_deg[e] += 1
                        inc[e].append(u)
            init_legs[u] = mask
            init_log2_size[u] = _mask_sum_log2(mask, idx_log2, self.all_one)

        self.init_legs = init_legs
        self.init_deg = init_deg
        self.init_log2_size = init_log2_size

        # Global regime context: uniform index dimensions x fraction of non-output hyperedges
        uniform = m > 0 and all(idx_log2[e] == idx_log2[0] for e in range(1, m))
        n_inner = 0
        n_hyper = 0
        for e in range(m):
            if idx_is_output[e]:
                continue
            n_inner += 1
            if init_deg[e] >= 3:
                n_hyper += 1
        self.ctx_uniform_hyper = float(n_hyper) / float(n_inner) if (uniform and n_inner > 0) else 0.0

        # Work guard, step 1 (the same ceilings and integers as the C99 engine)
        if sum(d * (d - 1) // 2 for d in init_deg if d >= 2) > MAX_PAIR_INCIDENCE:
            raise EngineCapacityError(_WORK_LIMIT_MESSAGE)

        adj_w: list[dict[int, float]] = [{} for _ in range(n)]
        for e in range(m):
            d = init_deg[e]
            if d < 2:
                continue
            wt = idx_log2[e] / float(d - 1)
            tens = inc[e]
            lt = len(tens)
            for i in range(lt):
                u = tens[i]
                row_u = adj_w[u]
                for j in range(i + 1, lt):
                    v = tens[j]
                    row_u[v] = row_u.get(v, 0.0) + wt

        deg_w = [0.0] * n
        nbr_list: list[list[int]] = [[] for _ in range(n)]
        init_adj = [0] * n
        for u in range(n):
            row_u = adj_w[u]
            # Upper-triangular keys only (v > u): mirrored lower entries are added below and must
            # not be visited again, or degrees double and neighbor lists gain duplicates.
            for v in sorted(k for k in row_u if k > u):
                w_uv = row_u[v]
                if w_uv > 0.0:
                    adj_w[v][u] = w_uv
                    deg_w[u] += w_uv
                    deg_w[v] += w_uv
                    nbr_list[u].append(v)
                    nbr_list[v].append(u)
                    init_adj[u] |= 1 << v
                    init_adj[v] |= 1 << u
        self.init_adj = init_adj

        # Work guard, steps 2 and 3: adjacent pairs and the rollout work estimate
        if sum(len(row) for row in nbr_list) // 2 > MAX_ADJ_PAIRS:
            raise EngineCapacityError(_WORK_LIMIT_MESSAGE)
        if guard_work_estimate(n, m, nbr_list) > MAX_WORK_ESTIMATE:
            raise EngineCapacityError(_WORK_LIMIT_MESSAGE)

        # 1. Double-BFS peripheral eccentricity & diameter sweep coordinate
        start = 0
        for u in range(1, n):
            if deg_w[u] < deg_w[start] - 1e-12 or (
                abs(deg_w[u] - deg_w[start]) <= 1e-12 and init_log2_size[u] < init_log2_size[start]
            ):
                start = u

        def _bfs(src: int) -> tuple[list[int], int]:
            dist = [-1] * n
            dist[src] = 0
            q = [src]
            qh = 0
            last = src
            while qh < len(q):
                u = q[qh]
                qh += 1
                last = u
                for v in nbr_list[u]:
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        q.append(v)
            return dist, last

        _, pole_a = _bfs(start)
        dist_a, pole_b = _bfs(pole_a)
        diam = dist_a[pole_b] if dist_a[pole_b] >= 1 else 1
        dist_b, _ = _bfs(pole_b)

        periph = [0.0] * n
        axis_pos = [0.0] * n
        inv_diam = float(diam)
        for u in range(n):
            da = dist_a[u] if dist_a[u] >= 0 else diam
            db = dist_b[u] if dist_b[u] >= 0 else diam
            periph[u] = float(da if da > db else db) / inv_diam
            axis_pos[u] = float(da - db) / inv_diam
        self.periph = periph
        self.axis_pos = axis_pos

        # 2. 2D Spectral Coordinates via lazy random walk M = 0.5*(I + D^-1 W)
        pi = [deg_w[u] if deg_w[u] > 1e-9 else 1.0 for u in range(n)]
        pi_sum = sum(pi)
        pi = [p / pi_sum for p in pi]

        v1 = [axis_pos[u] + 0.07 * math.sin(float(u + 1) * 1.6180339887) for u in range(n)]
        v2 = [(periph[u] - 0.75) + 0.13 * math.cos(float(u + 1) * 2.7182818284) for u in range(n)]

        for _ in range(28):
            mean1 = 0.0
            for u in range(n):
                mean1 += pi[u] * v1[u]
            norm1 = 0.0
            for u in range(n):
                v1[u] -= mean1
                norm1 += pi[u] * v1[u] * v1[u]
            norm1 = math.sqrt(norm1)
            if norm1 > 1e-12:
                for u in range(n):
                    v1[u] /= norm1
            nxt = [0.0] * n
            for u in range(n):
                if deg_w[u] > 1e-9:
                    s = 0.0
                    row_u = adj_w[u]
                    for nb in nbr_list[u]:
                        s += row_u[nb] * v1[nb]
                    nxt[u] = 0.5 * v1[u] + 0.5 * (s / deg_w[u])
                else:
                    nxt[u] = v1[u]
            v1 = nxt

        mean1 = sum(pi[u] * v1[u] for u in range(n))
        norm1 = 0.0
        for u in range(n):
            v1[u] -= mean1
            norm1 += pi[u] * v1[u] * v1[u]
        norm1 = math.sqrt(norm1)
        if norm1 > 1e-12:
            for u in range(n):
                v1[u] /= norm1
        corr = sum(v1[u] * axis_pos[u] for u in range(n))
        if corr < 0.0:
            v1 = [-x for x in v1]

        for _ in range(28):
            mean2 = 0.0
            proj12 = 0.0
            for u in range(n):
                mean2 += pi[u] * v2[u]
                proj12 += pi[u] * v1[u] * v2[u]
            norm2 = 0.0
            for u in range(n):
                v2[u] = v2[u] - mean2 - proj12 * v1[u]
                norm2 += pi[u] * v2[u] * v2[u]
            norm2 = math.sqrt(norm2)
            if norm2 > 1e-12:
                for u in range(n):
                    v2[u] /= norm2
            nxt = [0.0] * n
            for u in range(n):
                if deg_w[u] > 1e-9:
                    s = 0.0
                    row_u = adj_w[u]
                    for nb in nbr_list[u]:
                        s += row_u[nb] * v2[nb]
                    nxt[u] = 0.5 * v2[u] + 0.5 * (s / deg_w[u])
                else:
                    nxt[u] = v2[u]
            v2 = nxt

        mean2 = 0.0
        proj12 = 0.0
        for u in range(n):
            mean2 += pi[u] * v2[u]
            proj12 += pi[u] * v1[u] * v2[u]
        norm2 = 0.0
        for u in range(n):
            v2[u] = v2[u] - mean2 - proj12 * v1[u]
            norm2 += pi[u] * v2[u] * v2[u]
        norm2 = math.sqrt(norm2)
        if norm2 > 1e-12:
            for u in range(n):
                v2[u] /= norm2

        self.x1 = v1
        self.x2 = v2

        # 3. Weighted label propagation communities (matching insertion sort stability)
        n_comm = int(math.sqrt(float(n)))
        n_comm = max(2, min(12, n_comm))
        ord_nodes = list(range(n))
        for i in range(1, n):
            key = ord_nodes[i]
            j = i - 1
            while j >= 0 and v1[ord_nodes[j]] > v1[key]:
                ord_nodes[j + 1] = ord_nodes[j]
                j -= 1
            ord_nodes[j + 1] = key

        comm = [0] * n
        for i, u in enumerate(ord_nodes):
            comm[u] = (i * n_comm) // n

        for p_idx in range(4):
            c_sz = [0] * n_comm
            for u in range(n):
                c_sz[comm[u]] += 1
            max_csz = (2 * n) // n_comm + 2
            for ii in range(n):
                u = ord_nodes[(n - 1 - ii) if (p_idx & 1) else ii]
                cur_c = comm[u]
                c_wt = [0.0] * n_comm
                row_u = adj_w[u]
                for nb in nbr_list[u]:
                    c_wt[comm[nb]] += row_u[nb]
                best_c = cur_c
                denom_c = c_sz[cur_c] if c_sz[cur_c] > 1 else 1
                best_score = c_wt[cur_c] / math.sqrt(float(denom_c))
                for c in range(n_comm):
                    if c == cur_c or c_sz[c] >= max_csz:
                        continue
                    sc = c_wt[c] / math.sqrt(float(c_sz[c] + 1))
                    if sc > best_score + 1e-9:
                        best_score = sc
                        best_c = c
                if best_c != cur_c:
                    c_sz[cur_c] -= 1
                    c_sz[best_c] += 1
                    comm[u] = best_c
        self.comm = comm


class _Tree:
    __slots__ = (
        "left",
        "legs",
        "log2_flops",
        "log2_size",
        "mass",
        "n_leaves",
        "parent",
        "peak_log2_size",
        "right",
        "root",
        "total_log2_flops",
    )

    def __init__(self, n: int) -> None:
        nn = 2 * n - 1
        self.n_leaves = n
        self.root = nn - 1
        self.left = [-1] * nn
        self.right = [-1] * nn
        self.parent = [-1] * nn
        self.mass = [0] * nn
        self.legs = [0] * nn
        self.log2_size = [0.0] * nn
        self.log2_flops = [-1e30] * nn
        self.total_log2_flops = 0.0
        self.peak_log2_size = 0.0

    def metrics(self) -> tuple[float, float]:
        n = self.n_leaves
        tot_f = -1e30
        peak = 0.0
        for i in range(n):
            if self.log2_size[i] > peak:
                peak = self.log2_size[i]
        for p in range(n, 2 * n - 1):
            tot_f = _log2_add(tot_f, self.log2_flops[p])
            if self.log2_size[p] > peak:
                peak = self.log2_size[p]
        return (tot_f * LOG10_2 if tot_f > -1e20 else 0.0), peak


def _build_tree_from_ssa(
    pg: _PrecompGraph,
    idx_log2: Sequence[float],
    idx_is_output: Sequence[int],
    ssa: Sequence[tuple[int, int]],
) -> _Tree:
    n = pg.n
    tr = _Tree(n)
    rem_cnt = list(pg.init_deg)
    active = [False] * (2 * n - 1)
    for i in range(n):
        tr.legs[i] = pg.init_legs[i]
        tr.log2_size[i] = pg.init_log2_size[i]
        tr.mass[i] = 1
        active[i] = True

    for step, (u, v) in enumerate(ssa):
        p = n + step
        if u < 0 or u >= p or v < 0 or v >= p or u == v or not active[u] or not active[v]:
            raise RuntimeError("invalid contraction tree in pure-Python backend")
        active[u] = False
        active[v] = False
        active[p] = True
        tr.left[p] = u
        tr.right[p] = v
        tr.parent[u] = p
        tr.parent[v] = p
        tr.mass[p] = tr.mass[u] + tr.mass[v]

        lu = tr.legs[u]
        lv = tr.legs[v]
        uni = lu | lv
        tr.log2_flops[p] = _mask_sum_log2(uni, idx_log2, pg.all_one)
        out_m = 0
        for e in _iter_bits(uni):
            bit = 1 << e
            cnt_uv = (1 if (lu & bit) else 0) + (1 if (lv & bit) else 0)
            keep = bool(idx_is_output[e]) or (rem_cnt[e] > cnt_uv)
            rem_cnt[e] = rem_cnt[e] - cnt_uv + (1 if keep else 0)
            if keep:
                out_m |= bit
        tr.legs[p] = out_m
        tr.log2_size[p] = _mask_sum_log2(out_m, idx_log2, pg.all_one)

    if tr.legs[tr.root] != pg.output_mask:
        raise RuntimeError("output index mismatch in pure-Python backend")
    l10, pk = tr.metrics()
    tr.total_log2_flops = l10 / LOG10_2
    tr.peak_log2_size = pk
    return tr


def _reconstruct_dp_subtree(
    tr: _Tree,
    idx_log2: Sequence[float],
    all_one: bool,
    root: int,
    frontier: Sequence[int],
    internal_pool: Sequence[int],
    best_a: Sequence[int],
    res_legs: Sequence[int],
    res_size: Sequence[float],
    mask: int,
    next_slot: list[int],
    is_top: bool,
) -> int:
    if (mask & (mask - 1)) == 0:
        return frontier[mask.bit_length() - 1]
    a_m = best_a[mask]
    b_m = mask ^ a_m
    if is_top:
        nid = root
    else:
        nid = internal_pool[next_slot[0]]
        next_slot[0] += 1
    lc = _reconstruct_dp_subtree(
        tr, idx_log2, all_one, root, frontier, internal_pool, best_a, res_legs, res_size, a_m, next_slot, False
    )
    rc = _reconstruct_dp_subtree(
        tr, idx_log2, all_one, root, frontier, internal_pool, best_a, res_legs, res_size, b_m, next_slot, False
    )
    tr.left[nid] = lc
    tr.right[nid] = rc
    tr.parent[lc] = nid
    tr.parent[rc] = nid
    tr.mass[nid] = tr.mass[lc] + tr.mass[rc]
    tr.legs[nid] = res_legs[mask]
    tr.log2_size[nid] = res_size[mask]
    tr.log2_flops[nid] = _mask_sum_log2(tr.legs[lc] | tr.legs[rc], idx_log2, all_one)
    return nid


def _reconfigure_dp(
    pg: _PrecompGraph,
    idx_log2: Sequence[float],
    tr: _Tree,
    max_k: int,
    max_sweeps: int,
) -> int:
    if max_k < 3 or max_sweeps <= 0:
        return 0
    if max_k > MAX_RECONF_K:
        max_k = MAX_RECONF_K
    n = tr.n_leaves
    all_one = pg.all_one
    total_swaps = 0

    for sweep in range(max_sweeps):
        improved = False
        peak_cap = tr.peak_log2_size

        for step in range(n - 1):
            root = (n + step) if (sweep & 1) else (2 * n - 2 - step)
            if tr.mass[root] < 3:
                continue

            frontier = [root]
            internal_pool: list[int] = []
            while len(frontier) < max_k:
                pick = -1
                best_key = -1e30
                for i, nd in enumerate(frontier):
                    if nd >= n:
                        key = tr.log2_flops[nd] + 0.01 * float(tr.mass[nd])
                        if key > best_key:
                            best_key = key
                            pick = i
                if pick < 0:
                    break
                nd = frontier[pick]
                internal_pool.append(nd)
                frontier[pick] = tr.left[nd]
                frontier.append(tr.right[nd])

            k = len(frontier)
            if k < 3 or len(internal_pool) != k - 1:
                continue

            cur_f = -1e30
            for nd in internal_pool:
                cur_f = _log2_add(cur_f, tr.log2_flops[nd])

            full = (1 << k) - 1
            sub_uni = [0] * (full + 1)
            for m_bits in range(1, full + 1):
                lsb = (m_bits & -m_bits).bit_length() - 1
                sub_uni[m_bits] = sub_uni[m_bits & (m_bits - 1)] | tr.legs[frontier[lsb]]

            ext_mask = tr.legs[root]
            res_legs = [0] * (full + 1)
            res_size = [0.0] * (full + 1)
            for m_bits in range(1, full + 1):
                if (m_bits & (m_bits - 1)) == 0:
                    i = m_bits.bit_length() - 1
                    res_legs[m_bits] = tr.legs[frontier[i]]
                    res_size[m_bits] = tr.log2_size[frontier[i]]
                else:
                    comp = full ^ m_bits
                    rl = sub_uni[m_bits] & (ext_mask | sub_uni[comp])
                    res_legs[m_bits] = rl
                    res_size[m_bits] = _mask_sum_log2(rl, idx_log2, all_one)

            dp_flops = [-1e30] * (full + 1)
            dp_peak = [0.0] * (full + 1)
            best_a = [0] * (full + 1)

            for m_bits in range(1, full + 1):
                if (m_bits & (m_bits - 1)) == 0:
                    continue
                best_f = 1e30
                best_p = 1e30
                ba = 0
                have_under = False
                a = (m_bits - 1) & m_bits
                while a > 0:
                    b = m_bits ^ a
                    if a < b:
                        step_f = _mask_sum_log2(res_legs[a] | res_legs[b], idx_log2, all_one)
                        tot_f = _log2_add3(dp_flops[a], dp_flops[b], step_f)
                        tot_p = dp_peak[a] if dp_peak[a] > dp_peak[b] else dp_peak[b]
                        if res_size[m_bits] > tot_p:
                            tot_p = res_size[m_bits]
                        under = tot_p <= peak_cap + 1e-6
                        take = (under and not have_under) or (
                            under == have_under
                            and (
                                tot_f < best_f - 1e-9
                                or (abs(tot_f - best_f) <= 1e-9 and tot_p < best_p - 1e-9)
                            )
                        )
                        if take:
                            have_under = under
                            best_f = tot_f
                            best_p = tot_p
                            ba = a
                    a = (a - 1) & m_bits
                dp_flops[m_bits] = best_f
                dp_peak[m_bits] = best_p
                best_a[m_bits] = ba

            if dp_flops[full] < cur_f - 1e-6 and dp_peak[full] <= peak_cap + 1e-6:
                _reconstruct_dp_subtree(
                    tr,
                    idx_log2,
                    all_one,
                    root,
                    frontier,
                    internal_pool,
                    best_a,
                    res_legs,
                    res_size,
                    full,
                    [1],
                    True,
                )
                improved = True
                total_swaps += 1
                l10, pk = tr.metrics()
                tr.total_log2_flops = l10 / LOG10_2
                tr.peak_log2_size = pk
                peak_cap = pk
        if not improved:
            break
    return total_swaps


def _emit_ssa_dfs(tr: _Tree) -> list[tuple[int, int]]:
    n = tr.n_leaves
    out: list[tuple[int, int]] = []

    def _rec(node: int) -> int:
        if node < n:
            return node
        lu = _rec(tr.left[node])
        rv = _rec(tr.right[node])
        idx = len(out)
        out.append((lu, rv))
        return n + idx

    _rec(tr.root)
    return out


def _cand_better(l10_a: float, pk_a: float, l10_b: float, pk_b: float) -> bool:
    return (l10_a < l10_b - 1e-9) or (abs(l10_a - l10_b) <= 1e-9 and pk_a < pk_b - 1e-9)


def run_python_engine(
    n_tensors: int,
    n_indices: int,
    tensor_ptr: Sequence[int],
    tensor_idx: Sequence[int],
    idx_dim: Sequence[int],
    idx_log2: Sequence[float],
    idx_is_output: Sequence[int],
    *,
    mode: int,
    rule_id: int,
    weights: Sequence[float] | None = None,
    max_restarts: int = 1,
    reconf_k: int = 0,
    reconf_sweeps: int = 0,
    max_time_ms: float = 0.0,
    seed: int = 20261223,
) -> tuple[list[tuple[int, int]], FallbackOut]:
    """Run the pure-Python contraction engine with exact parity to the C99 engine."""
    del idx_dim  # dimensions are encoded directly in idx_log2
    t0 = time.perf_counter()
    if n_tensors < 2:
        raise ValueError("n_tensors must be >= 2")
    if rule_id in RULE_WEIGHT_COUNTS:
        need_w = RULE_WEIGHT_COUNTS[rule_id]
        if weights is None or len(weights) != need_w:
            raise ValueError(f"rule {rule_id} requires exactly {need_w} weights")
    elif rule_id not in (RULE_COMPACT, RULE_PRIMARY):
        raise ValueError(f"unknown rule id {rule_id}")
    ext = rule_id == RULE_LINEAR_X

    pg = _PrecompGraph(n_tensors, n_indices, tensor_ptr, tensor_idx, idx_log2, idx_is_output)
    n = pg.n
    m = pg.m
    all_one = pg.all_one
    output_mask = pg.output_mask
    ctx_uniform_hyper = pg.ctx_uniform_hyper

    max_r = 1 if mode == MODE_SINGLE else max(1, max_restarts)
    if mode == MODE_MULTISTART and max_time_ms > 0.0 and max_r < 100000:
        max_r = 100000

    temp_ladder = (0.0, 0.0, 0.08, 0.16, 0.28, 0.45, 0.70, 1.05)
    rng = _SplitMix64(seed ^ 0x9E3779B97F4A7C15)
    pairs_scored = 0
    pairs_recomputed = 0
    restarts_run = 0
    rollout_cutoff_ms = max_time_ms * 0.72 if max_time_ms > 0.0 else 0.0

    def _run_rollout(temp: float, flip_axis: bool) -> tuple[list[tuple[int, int]], float, float]:
        nonlocal pairs_scored, pairs_recomputed
        rem_cnt = list(pg.init_deg)
        elim_on_1 = 0
        elim_on_2 = 0
        rem3_mask = 0
        for e in range(m):
            if not idx_is_output[e]:
                rc = rem_cnt[e]
                if rc == 1:
                    elim_on_1 |= 1 << e
                elif rc == 2:
                    elim_on_2 |= 1 << e
                elif rc == 3:
                    rem3_mask |= 1 << e

        sign = -1.0 if flip_axis else 1.0
        active = [True] * n
        ssa_id = list(range(n))
        mass = [1] * n
        comm = list(pg.comm)
        legs = list(pg.init_legs)
        adj = list(pg.init_adj)
        lsize = list(pg.init_log2_size)
        rank_t = [legs[u].bit_count() for u in range(n)]
        x1 = [sign * v for v in pg.x1]
        x2 = list(pg.x2)
        periph = list(pg.periph)
        axis_pos = [sign * v for v in pg.axis_pos]
        cur_peak = max(lsize) if lsize else 0.0

        act_list = list(range(n))
        node_ver = [1] * n

        # Primal co-occurrence rows (extended features only): pco[e] = union of legs containing e
        pco = [0] * m
        if ext:
            for u in range(n):
                lu0 = legs[u]
                for e in _iter_bits(lu0):
                    pco[e] |= lu0
        # Per-u dict/sorted list of v > u -> [ver, log_out, imb, shn, c0, c1, c2]
        adj_cache: list[list[list[float | int]]] = [[] for _ in range(n)]
        for u in range(n):
            mask = adj[u] >> (u + 1)
            base = u + 1
            while mask:
                lsb = mask & -mask
                v = base + lsb.bit_length() - 1
                adj_cache[u].append([v, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                mask ^= lsb

        def _compute_static(u: int, v: int) -> tuple[float, float, float, float, float, float]:
            lu = legs[u]
            lv = legs[v]
            uni = lu | lv
            sh = lu & lv
            diff = lu ^ lv
            elim = (sh & elim_on_2) | (diff & elim_on_1)
            out_m = uni & ~elim
            hyp_surv = sh & ~elim

            log_out = _mask_sum_log2(out_m, idx_log2, all_one)
            log_flops = _mask_sum_log2(uni, idx_log2, all_one)
            sa = lsize[u]
            sb = lsize[v]
            smax = sa if sa > sb else sb
            smin = sa if sa < sb else sb
            log_sum_ab = _log2_add(sa, sb)

            mu = mass[u]
            mv = mass[v]
            imb = abs(float(mu - mv)) / float(mu + mv)

            uv_clear = ~((1 << u) | (1 << v))
            au = adj[u] & uv_clear
            av = adj[v] & uv_clear
            union_n = (au | av).bit_count()
            shn = float((au & av).bit_count()) / float(union_n) if union_n > 0 else 0.0

            log_elim = _mask_sum_log2(elim, idx_log2, all_one)
            log_sh = _mask_sum_log2(sh, idx_log2, all_one)
            log_hsurv = _mask_sum_log2(hyp_surv, idx_log2, all_one)
            net_delta = log_out - smax
            size_rem_oe = log_out - log_sum_ab
            r_out = out_m.bit_count()
            r_max = rank_t[u] if rank_t[u] > rank_t[v] else rank_t[v]
            r_delta = float(r_out - r_max)

            best_la_delta = 0.0
            best_la_flops = 0.0
            found_la = False
            nbr_lsum = 0.0
            nbr_cnt = 0
            e2_after = (elim_on_2 & ~elim) | (hyp_surv & rem3_mask)
            e1_after = elim_on_1 & ~elim
            nb_m = (adj[u] | adj[v]) & uv_clear
            while nb_m:
                lsb = nb_m & -nb_m
                z = lsb.bit_length() - 1
                nb_m ^= lsb
                if not active[z]:
                    continue
                lz = legs[z]
                u2 = out_m | lz
                e2 = ((out_m & lz) & e2_after) | ((out_m ^ lz) & e1_after)
                la_fl = _mask_sum_log2(u2, idx_log2, all_one)
                la_sz = _mask_sum_log2(u2 & ~e2, idx_log2, all_one)
                la_mx = log_out if log_out > lsize[z] else lsize[z]
                ld = la_sz - la_mx
                lf = la_fl - log_flops
                if not found_la or ld < best_la_delta:
                    best_la_delta = ld
                if not found_la or lf < best_la_flops:
                    best_la_flops = lf
                found_la = True
                if ext:
                    nbr_lsum += lsize[z]
                    nbr_cnt += 1

            dx1 = x1[u] - x1[v]
            dx2 = x2[u] - x2[v]
            feat = [
                log_out,
                smax,
                smin,
                log_flops,
                log_elim,
                log_sh,
                log_hsurv,
                net_delta,
                size_rem_oe,
                float(r_out),
                r_delta,
                shn,
                best_la_delta,
                best_la_flops,
                log_out / float(mu + mv),
                math.log2(float(mu + mv)),
                imb,
                math.sqrt(dx1 * dx1 + dx2 * dx2),
                0.5 * (abs(x1[u]) + abs(x1[v])),
                1.0 if comm[u] == comm[v] else 0.0,
                0.5 * (periph[u] + periph[v]),
                0.5 * (axis_pos[u] + axis_pos[v]),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
            if ext:
                # Exact primal-graph (index co-occurrence) elimination features
                b_side = out_m & lv & ~lu
                a_side = out_m & lu & ~lv
                n_b = b_side.bit_count()
                fill = 0
                n_a = 0
                for a in _iter_bits(a_side):
                    n_a += 1
                    fill += (b_side & ~pco[a]).bit_count()
                bucket_min = 0.0
                found_bucket = False
                for e in _iter_bits(sh & ~output_mask):
                    pe = pco[e]
                    if all_one:
                        c = float(pe.bit_count() - 1)
                    else:
                        c = 0.0
                        for x in _iter_bits(pe):
                            if x != e:
                                c += idx_log2[x]
                    if not found_bucket or c < bucket_min:
                        bucket_min = c
                    found_bucket = True
                feat[24] = math.log2(1.0 + float(fill))
                feat[25] = float(fill) / (float(n_a) * float(n_b)) if (n_a > 0 and n_b > 0) else 0.0
                feat[26] = 1.0 if (fill == 0 and elim != 0) else 0.0
                feat[27] = bucket_min if found_bucket else log_out
                feat[28] = (log_out - nbr_lsum / float(nbr_cnt)) if nbr_cnt > 0 else 0.0
                feat[29] = ctx_uniform_hyper
            c0, c1, c2 = _precompute_rule_terms(rule_id, weights, feat)
            return log_out, imb, shn, c0, c1, c2

        ssa_path: list[tuple[int, int]] = []
        sum_imb = 0.0
        sum_shn = 0.0

        for step in range(n - 1):
            prog_frac = float(step) / float(n - 2) if n > 2 else 1.0
            best_u = -1
            best_v = -1
            best_imb = 0.0
            best_shn = 0.0

            if temp <= 1e-12:
                best_val = 1e30
                have_cand = False
                for u in act_list:
                    pv = adj_cache[u]
                    if not pv:
                        continue
                    ver_u = node_ver[u]
                    for cp in pv:
                        v = int(cp[0])
                        need = ver_u if ver_u > node_ver[v] else node_ver[v]
                        if int(cp[1]) < need:
                            lout, imb, shn, c0, c1, c2 = _compute_static(u, v)
                            cp[1] = need
                            cp[2] = lout
                            cp[3] = imb
                            cp[4] = shn
                            cp[5] = c0
                            cp[6] = c1
                            cp[7] = c2
                            pairs_recomputed += 1
                        sc = _eval_live_score(
                            rule_id,
                            weights,
                            float(cp[5]),
                            float(cp[6]),
                            float(cp[7]),
                            float(cp[2]),
                            cur_peak,
                            prog_frac,
                        )
                        pairs_scored += 1
                        if not have_cand or sc < best_val - 1e-12:
                            have_cand = True
                            best_val = sc
                            best_u = u
                            best_v = v
                            best_imb = float(cp[3])
                            best_shn = float(cp[4])
                if not have_cand:
                    n_act = len(act_list)
                    for ia in range(n_act):
                        u = act_list[ia]
                        for ib in range(ia + 1, n_act):
                            v = act_list[ib]
                            lout, imb, shn, c0, c1, c2 = _compute_static(u, v)
                            sc = _eval_live_score(
                                rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac
                            )
                            pairs_recomputed += 1
                            pairs_scored += 1
                            if not have_cand or sc < best_val - 1e-12:
                                have_cand = True
                                best_val = sc
                                best_u = u
                                best_v = v
                                best_imb = imb
                                best_shn = shn
            else:
                cands: list[tuple[int, int, float, float, float]] = []
                min_sc = 1e30
                max_sc = -1e30
                for u in act_list:
                    pv = adj_cache[u]
                    if not pv:
                        continue
                    ver_u = node_ver[u]
                    for cp in pv:
                        v = int(cp[0])
                        need = ver_u if ver_u > node_ver[v] else node_ver[v]
                        if int(cp[1]) < need:
                            lout, imb, shn, c0, c1, c2 = _compute_static(u, v)
                            cp[1] = need
                            cp[2] = lout
                            cp[3] = imb
                            cp[4] = shn
                            cp[5] = c0
                            cp[6] = c1
                            cp[7] = c2
                            pairs_recomputed += 1
                        sc = _eval_live_score(
                            rule_id,
                            weights,
                            float(cp[5]),
                            float(cp[6]),
                            float(cp[7]),
                            float(cp[2]),
                            cur_peak,
                            prog_frac,
                        )
                        pairs_scored += 1
                        cands.append((u, v, sc, float(cp[3]), float(cp[4])))
                        if sc < min_sc:
                            min_sc = sc
                        if sc > max_sc:
                            max_sc = sc
                if not cands:
                    n_act = len(act_list)
                    for ia in range(n_act):
                        u = act_list[ia]
                        for ib in range(ia + 1, n_act):
                            v = act_list[ib]
                            lout, imb, shn, c0, c1, c2 = _compute_static(u, v)
                            sc = _eval_live_score(
                                rule_id, weights, c0, c1, c2, lout, cur_peak, prog_frac
                            )
                            pairs_recomputed += 1
                            pairs_scored += 1
                            cands.append((u, v, sc, imb, shn))
                            if sc < min_sc:
                                min_sc = sc
                            if sc > max_sc:
                                max_sc = sc
                best_ci = 0
                if len(cands) > 1:
                    spread = max(0.25, min(40.0, max_sc - min_sc))
                    noise_scale = temp * spread * 0.25
                    best_val = 1e30
                    for ci, (_, _, sc, _, _) in enumerate(cands):
                        noisy = sc - noise_scale * rng.gumbel()
                        if noisy < best_val:
                            best_val = noisy
                            best_ci = ci
                best_u, best_v, _, best_imb, best_shn = cands[best_ci]

            u = best_u
            v = best_v
            sum_imb += best_imb
            sum_shn += best_shn
            ssa_path.append((ssa_id[u], ssa_id[v]))

            lu = legs[u]
            lv = legs[v]
            uni = lu | lv
            out_m = 0
            for e in _iter_bits(uni):
                bit = 1 << e
                cnt_uv = (1 if (lu & bit) else 0) + (1 if (lv & bit) else 0)
                keep = bool(idx_is_output[e]) or (rem_cnt[e] > cnt_uv)
                rem_cnt[e] = rem_cnt[e] - cnt_uv + (1 if keep else 0)
                if keep:
                    out_m |= bit
                if not idx_is_output[e]:
                    elim_on_1 &= ~bit
                    elim_on_2 &= ~bit
                    rem3_mask &= ~bit
                    rc = rem_cnt[e]
                    if rc == 1:
                        elim_on_1 |= bit
                    elif rc == 2:
                        elim_on_2 |= bit
                    elif rc == 3:
                        rem3_mask |= bit

            if ext:
                # Merged tensor's legs become a primal clique; eliminated indices leave every row
                keep_rows = ~(uni & ~out_m)
                for a in _iter_bits(out_m):
                    pco[a] = (pco[a] | out_m) & keep_rows

            mu_d = float(mass[u])
            mv_d = float(mass[v])
            ms_d = mu_d + mv_d
            x1[u] = (mu_d * x1[u] + mv_d * x1[v]) / ms_d
            x2[u] = (mu_d * x2[u] + mv_d * x2[v]) / ms_d
            periph[u] = (mu_d * periph[u] + mv_d * periph[v]) / ms_d
            axis_pos[u] = (mu_d * axis_pos[u] + mv_d * axis_pos[v]) / ms_d
            if mass[v] > mass[u]:
                comm[u] = comm[v]
            mass[u] += mass[v]
            ssa_id[u] = n + step
            legs[u] = out_m
            lsize[u] = _mask_sum_log2(out_m, idx_log2, all_one)
            rank_t[u] = out_m.bit_count()
            if lsize[u] > cur_peak + 1e-9:
                cur_peak = lsize[u]

            active[v] = False
            idx_v = act_list.index(v)
            act_list[idx_v] = act_list[-1]
            act_list.pop()

            old_adj_u = adj[u]
            old_adj_v = adj[v]
            cand_nb = (old_adj_u | old_adj_v) & ~((1 << u) | (1 << v))
            adj[u] = 0
            adj[v] = 0
            adj_cache[u].clear()
            adj_cache[v].clear()

            next_ver = step + 2
            bit_u = 1 << u
            bit_v = 1 << v
            for z in _iter_bits(cand_nb):
                if not active[z]:
                    continue
                bit_z = 1 << z
                was_u = bool(old_adj_u & bit_z)
                was_v = bool(old_adj_v & bit_z)
                adj[z] &= ~(bit_u | bit_v)
                if was_v and z < v:
                    pv_z = adj_cache[z]
                    for pi_idx, entry in enumerate(pv_z):
                        if entry[0] == v:
                            del pv_z[pi_idx]
                            break
                now_u = bool(legs[u] & legs[z])
                if now_u:
                    adj[u] |= bit_z
                    adj[z] |= bit_u
                    if z > u:
                        adj_cache[u].append([z, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                    elif not was_u:
                        pv_z = adj_cache[z]
                        lo, hi = 0, len(pv_z)
                        while lo < hi:
                            mid = (lo + hi) >> 1
                            if int(pv_z[mid][0]) < u:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo < len(pv_z) and pv_z[lo][0] == u:
                            pv_z[lo][1] = 0
                        else:
                            pv_z.insert(lo, [u, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                elif was_u and z < u:
                    pv_z = adj_cache[z]
                    for pi_idx, entry in enumerate(pv_z):
                        if entry[0] == u:
                            del pv_z[pi_idx]
                            break
                node_ver[z] = next_ver
            node_ver[u] = next_ver

        denom = float(n - 1) if n > 1 else 1.0
        return ssa_path, sum_imb / denom, sum_shn / denom

    # Top-K=4 diverse restart pool + protected r=0
    pool: list[dict[str, object]] = []
    r0_entry: dict[str, object] | None = None

    for r in range(max_r):
        if r > 0 and max_time_ms > 0.0 and ((time.perf_counter() - t0) * 1000.0) >= rollout_cutoff_ms:
            break
        temp = 0.0
        flip_axis = False
        if mode == MODE_MULTISTART:
            temp = 0.0 if r < 2 else temp_ladder[2 + ((r - 2) % 6)]
            flip_axis = bool(r & 1)
        ssa, imb, shn = _run_rollout(temp, flip_axis)
        tr = _build_tree_from_ssa(pg, idx_log2, idx_is_output, ssa)
        l10, pk = tr.metrics()
        restarts_run += 1

        entry: dict[str, object] = {
            "is_r0": r == 0,
            "raw_l10": l10,
            "raw_pk": pk,
            "imb": imb,
            "shn": shn,
            "ssa": ssa,
            "tr": tr,
        }
        if r == 0:
            r0_entry = entry

        dup = False
        for existing in pool:
            if (
                abs(float(existing["raw_l10"]) - l10) <= 1e-9
                and abs(float(existing["raw_pk"]) - pk) <= 1e-9
                and abs(float(existing["imb"]) - imb) <= 1e-6
                and abs(float(existing["shn"]) - shn) <= 1e-6
            ):
                dup = True
                break
        if dup:
            continue

        if len(pool) < TOP_K_RESTARTS:
            pool.append(entry)
        else:
            worst = 0
            for j in range(1, len(pool)):
                if _cand_better(
                    float(pool[worst]["raw_l10"]),
                    float(pool[worst]["raw_pk"]),
                    float(pool[j]["raw_l10"]),
                    float(pool[j]["raw_pk"]),
                ):
                    worst = j
            if _cand_better(l10, pk, float(pool[worst]["raw_l10"]), float(pool[worst]["raw_pk"])):
                pool[worst] = entry

    # Insertion sort ascending by raw (l10, pk)
    for i in range(1, len(pool)):
        key = pool[i]
        j = i - 1
        while j >= 0 and _cand_better(
            float(key["raw_l10"]),
            float(key["raw_pk"]),
            float(pool[j]["raw_l10"]),
            float(pool[j]["raw_pk"]),
        ):
            pool[j + 1] = pool[j]
            j -= 1
        pool[j + 1] = key

    if r0_entry is not None and not any(bool(e["is_r0"]) for e in pool):
        pool.append(r0_entry)

    sweeps = reconf_sweeps if reconf_sweeps > 0 else (2 if reconf_k <= 5 else 3)
    best_idx = 0
    best_final_l10 = 1e30
    best_final_pk = 1e30
    best_swaps = 0

    for ci, cand in enumerate(pool):
        tr = cand["tr"]
        assert isinstance(tr, _Tree)
        swaps = 0
        if reconf_k >= 3:
            within = (ci == 0) or (max_time_ms <= 0.0) or (((time.perf_counter() - t0) * 1000.0) < max_time_ms)
            if within:
                swaps = _reconfigure_dp(pg, idx_log2, tr, reconf_k, sweeps)
            elif bool(cand["is_r0"]):
                swaps = _reconfigure_dp(pg, idx_log2, tr, min(reconf_k, 5), 2)
        fl10, fpk = tr.metrics()
        if ci == 0 or _cand_better(fl10, fpk, best_final_l10, best_final_pk):
            best_idx = ci
            best_final_l10 = fl10
            best_final_pk = fpk
            best_swaps = swaps

    winner = pool[best_idx]
    win_tr = winner["tr"]
    assert isinstance(win_tr, _Tree)
    if best_swaps > 0:
        win_ssa = _emit_ssa_dfs(win_tr)
        win_tr = _build_tree_from_ssa(pg, idx_log2, idx_is_output, win_ssa)
        best_final_l10, best_final_pk = win_tr.metrics()
    else:
        win_ssa = list(winner["ssa"])  # type: ignore[arg-type]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    out = FallbackOut(
        restarts_run=restarts_run,
        reconf_swaps=best_swaps,
        log10_flops=best_final_l10,
        log2_peak=best_final_pk,
        log10_flops_raw=float(winner["raw_l10"]),
        log2_peak_raw=float(winner["raw_pk"]),
        wall_ms=wall_ms,
        pairs_scored=pairs_scored,
        pairs_recomputed=pairs_recomputed,
    )
    return win_ssa, out


__all__ = ["FallbackOut", "guard_work_estimate", "run_python_engine"]
