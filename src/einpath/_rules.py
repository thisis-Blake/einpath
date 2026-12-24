"""Frozen pairwise contraction scoring rules and feature definitions for einpath.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

from collections.abc import Sequence

NUM_FEATURES_V1 = 24
NUM_FEATURES = 30

FEATURE_NAMES: tuple[str, ...] = (
    "log_size_out",
    "log_size_max",
    "log_size_min",
    "log_flops",
    "log_dim_elim",
    "log_dim_shared",
    "log_dim_hyper_surv",
    "net_size_delta",
    "size_removed_oe",
    "rank_out",
    "rank_delta",
    "shared_nbr_frac",
    "lookahead_best_delta",
    "lookahead_best_flops",
    "boundary_cut_ratio",
    "mass_sum_log",
    "mass_imbalance",
    "spectral_dist",
    "spectral_endness",
    "same_community",
    "periph_mean",
    "axis_pos_mean",
    "step_vs_peak",
    "progress_frac",
    # v0.2 exact primal-graph (index co-occurrence) elimination features
    "fill_log",
    "fill_frac",
    "simplicial_merge",
    "min_elim_clique",
    "nbr_size_delta",
    "ctx_uniform_hyper",
)

# Frozen 24-weight linear control fitted via 18,000-evaluation CMA-ES on the exact same
# 24 features, retained for reproducible ablation benchmarks.
LINEAR_CONTROL_WEIGHTS: tuple[float, ...] = (
    1.0295165169170624,
    0.10480287590573442,
    0.26868389348821936,
    0.21351893902969668,
    -1.240738567496687,
    1.2132248723518746,
    0.11908301981971807,
    5.749270052242392,
    0.5455085660679416,
    0.3211071544939724,
    1.4522334725640957,
    -11.847281405287628,
    3.825775922928327,
    0.8147852138931094,
    -0.01418293212880044,
    -2.1775001084425907,
    -7.106299334799216,
    5.478568633639658,
    -1.353386671604227,
    -5.808110022850625,
    -27.162737364821677,
    -5.611676282774552,
    4.996215331948645,
    -4.930676099571958,
)

# Frozen 30-weight linear control (v0.2, `variant="linear30"`), fitted with the same
# 18,000-evaluation CMA-ES budget as the 24-weight control, on all 30 features (the 24 above
# plus the six exact primal-graph elimination features) and on synthetic training graphs only.
LINEAR_X_CONTROL_WEIGHTS: tuple[float, ...] = (
    -1.626141084773074,
    -1.9634561847718368,
    7.127764845629248,
    -4.2457466447419066,
    -29.09979387356442,
    -16.79068469961352,
    -1.9600530741582567,
    3.5453582243008848,
    6.6665078738708665,
    0.06974945787252422,
    37.21890234032877,
    29.857487418566595,
    23.786124916365086,
    -3.4846018924580995,
    0.25527505768567843,
    -9.99525294875355,
    28.80337089708258,
    17.1650393376549,
    -34.107674140882956,
    -28.486192599547056,
    61.0995232031498,
    -17.274549411157043,
    -2.5085016634202995,
    -13.817401115510354,
    0.5868898077127922,
    152.3861999340582,
    -50.601077997566065,
    2.759145897676477,
    3.4240315238987797,
    -33.34211432650872,
)


def compact_score(feat: Sequence[float]) -> float:
    """Default 10-line nonlinear pair-scoring rule (lower score contracts earlier)."""
    topo = (
        1.5 * feat[11]
        + 0.4 * (feat[19] + feat[20])
        + 0.25 * feat[21]
        - 0.6 * feat[17]
    )
    denom = -0.989062 + feat[3]
    ratio = (4.8525 * feat[4]) / denom if denom != 0.0 else 0.0
    return (
        0.2125 * feat[8]
        + 0.3 * feat[0]
        - 0.2 * feat[1]
        + 0.4 * feat[12]
        + (0.45 * feat[14]) / (2.0 + 0.15 * feat[1])
        - ratio
        - (1.4 - 0.8 * feat[23]) * topo
        + 0.45 * max(0.0, feat[22])
    )


def primary_score(feat: Sequence[float]) -> float:
    """Alternative richer nonlinear pair-scoring rule (lower score contracts earlier)."""
    g = 0.394708 / (0.733826 + 0.122134 * feat[1])
    spatial = feat[18] + feat[19] + feat[20] + feat[21] - feat[17]
    peak = feat[22]
    denom = 0.870349 + feat[3]
    ratio = (-0.712991 * (feat[4] + feat[5])) / denom if denom != 0.0 else 0.0
    return (
        0.474217 * (feat[8] + feat[10] + feat[12] + feat[14] * g)
        + 0.282961 * feat[7]
        + 0.218841 * (feat[0] + feat[3])
        + 0.237928 * min(2.007878, feat[13])
        - ratio
        - (1.88028 * feat[11]) * (1.054329 + 0.222533 * feat[19])
        - (0.617531 * (1.291816 - 0.690904 * feat[23])) * spatial
        + 0.4 * max(-0.5, peak)
        + (0.2 * max(0.0, peak)) * g
    )


def linear_score(feat: Sequence[float], weights: Sequence[float] = LINEAR_CONTROL_WEIGHTS) -> float:
    """Linear combination of the 24 v0.1 features (lower score contracts earlier)."""
    total = weights[0] * feat[0]
    for k in range(1, NUM_FEATURES_V1):
        total += weights[k] * feat[k]
    return total


__all__ = [
    "FEATURE_NAMES",
    "LINEAR_CONTROL_WEIGHTS",
    "LINEAR_X_CONTROL_WEIGHTS",
    "NUM_FEATURES",
    "NUM_FEATURES_V1",
    "compact_score",
    "linear_score",
    "primary_score",
]
