"""C99 ctypes engine loader with prebuilt wheel detection and cached on-demand compilation.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from einpath._rules import NUM_FEATURES, NUM_FEATURES_V1

ABI_VERSION = 3
MAX_TENSORS = 16384
MAX_INDICES = 32768

# Work guard ceilings, identical to the C99 engine (see the header of einpath_engine.c): tensor
# pairs met while building the adjacency, distinct adjacent tensor pairs, and estimated rollout
# work. Graphs above any of them are rejected with EngineCapacityError so callers fall back.
MAX_PAIR_INCIDENCE = 1 << 26
MAX_ADJ_PAIRS = 1 << 20
MAX_WORK_ESTIMATE = 1 << 34

RULE_COMPACT = 0
RULE_PRIMARY = 1
RULE_LINEAR = 2
# Rule id 3 is reserved: it belonged to an experimental rule that was never released.
RULE_LINEAR_X = 4

RULE_WEIGHT_COUNTS: dict[int, int] = {RULE_LINEAR: NUM_FEATURES_V1, RULE_LINEAR_X: NUM_FEATURES}

MODE_SINGLE = 0
MODE_MULTISTART = 1

FLAG_NO_INCREMENTAL = 1
# Testing aid: validate the graph and run the work guard only (no path; used by the test suite).
FLAG_GUARD_ONLY = 2

EINPATH_OK = 0
EINPATH_ERR_LIMITS = 1
EINPATH_ERR_INVALID_TREE = 2
EINPATH_ERR_BAD_RULE = 3
EINPATH_ERR_OOM = 4
EINPATH_ERR_BAD_INPUT = 5
EINPATH_ERR_WORK_LIMIT = 6

ERROR_NAMES: dict[int, str] = {
    EINPATH_OK: "ok",
    EINPATH_ERR_LIMITS: "graph_exceeds_engine_limits",
    EINPATH_ERR_INVALID_TREE: "invalid_contraction_tree",
    EINPATH_ERR_BAD_RULE: "invalid_scoring_rule",
    EINPATH_ERR_OOM: "out_of_memory",
    EINPATH_ERR_BAD_INPUT: "malformed_graph_input",
    EINPATH_ERR_WORK_LIMIT: "graph_exceeds_engine_work_limit",
}

# Error codes that mean "this graph is too big or too dense for the engine": callers fall back to a
# greedy path instead of failing.
CAPACITY_ERRORS = frozenset({EINPATH_ERR_LIMITS, EINPATH_ERR_OOM, EINPATH_ERR_WORK_LIMIT})


class EngineCapacityError(RuntimeError):
    """Raised when an engine rejects a graph for size, density, or memory reasons (callers may fall back)."""


class EinpathGraphC(ctypes.Structure):
    """C99 ABI struct matching ``EinpathGraphC``."""

    _fields_ = [
        ("n_tensors", ctypes.c_int32),
        ("n_indices", ctypes.c_int32),
        ("tensor_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("tensor_idx", ctypes.POINTER(ctypes.c_int32)),
        ("idx_dim", ctypes.POINTER(ctypes.c_int32)),
        ("idx_log2", ctypes.POINTER(ctypes.c_double)),
        ("idx_is_output", ctypes.POINTER(ctypes.c_uint8)),
    ]


class EinpathOutC(ctypes.Structure):
    """C99 ABI struct matching ``EinpathOutC``."""

    _fields_ = [
        ("err_code", ctypes.c_int32),
        ("restarts_run", ctypes.c_int32),
        ("reconf_swaps", ctypes.c_int32),
        ("valid_tree", ctypes.c_int32),
        ("log10_flops", ctypes.c_double),
        ("log2_peak", ctypes.c_double),
        ("log10_flops_raw", ctypes.c_double),
        ("log2_peak_raw", ctypes.c_double),
        ("mean_imbalance", ctypes.c_double),
        ("mean_shared_nbr", ctypes.c_double),
        ("early_peak_frac", ctypes.c_double),
        ("wall_ms", ctypes.c_double),
        ("pairs_scored", ctypes.c_int64),
        ("pairs_recomputed", ctypes.c_int64),
    ]


_LOCK = threading.Lock()
_C_LIB: ctypes.CDLL | None = None
_C_LIB_TRIED = False
_C_LIB_ERROR: str | None = None


def _shared_lib_suffix() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _cache_dir() -> Path:
    env_dir = os.environ.get("EINPATH_CACHE_DIR")
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        candidates.append(Path(xdg) / "einpath")
    candidates.append(Path(tempfile.gettempdir()) / "einpath-cache")
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            return path
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _find_prebuilt_lib() -> Path | None:
    pkg_dir = Path(__file__).resolve().parent
    suffix = _shared_lib_suffix()
    exact = pkg_dir / f"_libeinpath{suffix}"
    if exact.is_file():
        return exact
    for match in sorted(pkg_dir.glob(f"_libeinpath*{suffix}")):
        if match.is_file():
            return match
    return None


def _abi_ok(lib: ctypes.CDLL) -> bool:
    """Return True if ``lib`` exports the current engine ABI (rejects stale pre-v0.2 builds)."""
    try:
        fn = lib.einpath_abi_version
    except AttributeError:
        return False
    fn.argtypes = []
    fn.restype = ctypes.c_int32
    return int(fn()) == ABI_VERSION


def _compile_on_demand() -> Path | None:
    global _C_LIB_ERROR
    src_path = Path(__file__).resolve().parent / "_c_src" / "einpath_engine.c"
    if not src_path.is_file():
        _C_LIB_ERROR = f"C source not found at {src_path}"
        return None

    src_bytes = src_path.read_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    suffix = _shared_lib_suffix()
    cdir = _cache_dir()
    lib_path = cdir / f"libeinpath_{src_hash}{suffix}"
    if lib_path.is_file():
        return lib_path

    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        _C_LIB_ERROR = "no C99 compiler (cc/gcc/clang) found on PATH"
        return None

    pid = os.getpid()
    tmp_lib = cdir / f".libeinpath_{src_hash}_{pid}{suffix}"
    cmd = [
        compiler,
        "-O3",
        "-std=c99",
        "-ffp-contract=off",
        "-D_POSIX_C_SOURCE=200809L",
        "-shared",
        "-fPIC",
        str(src_path),
        "-lm",
        "-o",
        str(tmp_lib),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, check=False)
        if proc.returncode != 0 or not tmp_lib.is_file():
            _C_LIB_ERROR = f"C compilation failed (rc={proc.returncode}): {proc.stderr.strip()[:400]}"
            with contextlib.suppress(OSError):
                tmp_lib.unlink()
            return None
        os.replace(tmp_lib, lib_path)
        return lib_path
    except Exception as exc:
        _C_LIB_ERROR = f"C compilation error: {exc}"
        with contextlib.suppress(OSError):
            tmp_lib.unlink()
        return None


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.einpath_limits.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.einpath_limits.restype = None
    lib.einpath_eval.argtypes = [
        ctypes.POINTER(EinpathGraphC),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(EinpathOutC),
    ]
    lib.einpath_eval.restype = ctypes.c_int32
    return lib


def get_c_lib() -> ctypes.CDLL | None:
    """Return the loaded C99 library, or ``None`` if unavailable (allowing Python fallback)."""
    global _C_LIB, _C_LIB_TRIED, _C_LIB_ERROR
    if _C_LIB_TRIED:
        return _C_LIB
    with _LOCK:
        if _C_LIB_TRIED:
            return _C_LIB
        _C_LIB_TRIED = True
        if os.environ.get("EINPATH_PURE_PYTHON", "").lower() in {"1", "true", "yes"}:
            _C_LIB_ERROR = "disabled via EINPATH_PURE_PYTHON"
            return None
        candidates: list[Path | None] = [_find_prebuilt_lib()]
        for lib_path in candidates:
            if lib_path is None:
                continue
            try:
                lib = ctypes.CDLL(str(lib_path))
            except OSError as exc:
                _C_LIB_ERROR = f"failed loading {lib_path}: {exc}"
                continue
            if _abi_ok(lib):
                _C_LIB = _configure_cdll(lib)
                _C_LIB_ERROR = None
                return _C_LIB
            _C_LIB_ERROR = f"ignoring stale engine build at {lib_path} (ABI != {ABI_VERSION})"
        lib_path = _compile_on_demand()
        if lib_path is None:
            return None
        try:
            lib = ctypes.CDLL(str(lib_path))
        except OSError as exc:
            _C_LIB_ERROR = f"failed loading {lib_path}: {exc}"
            _C_LIB = None
            return None
        if not _abi_ok(lib):
            _C_LIB_ERROR = f"compiled engine at {lib_path} reports an unexpected ABI"
            _C_LIB = None
            return None
        _C_LIB = _configure_cdll(lib)
        _C_LIB_ERROR = None
        return _C_LIB


def last_c_lib_error() -> str | None:
    """Return the last reason the C99 library could not be loaded, if any."""
    return _C_LIB_ERROR


def engine_limits() -> tuple[int, int]:
    """Return ``(max_tensors, max_indices)`` supported by the loaded C99 engine (or the defaults)."""
    lib = get_c_lib()
    if lib is None:
        return MAX_TENSORS, MAX_INDICES
    mt, mi, nf = ctypes.c_int32(0), ctypes.c_int32(0), ctypes.c_int32(0)
    lib.einpath_limits(ctypes.byref(mt), ctypes.byref(mi), ctypes.byref(nf))
    return int(mt.value), int(mi.value)


def run_c_engine(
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
    flags: int = 0,
) -> tuple[list[tuple[int, int]], EinpathOutC]:
    """Run the C99 contraction engine and return ``(ssa_path, EinpathOutC)``."""
    lib = get_c_lib()
    if lib is None:
        raise RuntimeError(f"C99 backend is unavailable ({_C_LIB_ERROR or 'unknown reason'})")

    int32 = ctypes.c_int32
    double = ctypes.c_double
    uint8 = ctypes.c_uint8

    ptr_arr = (int32 * len(tensor_ptr))(*tensor_ptr)
    idx_arr = (int32 * max(1, len(tensor_idx)))(*(tensor_idx or (0,)))
    dim_arr = (int32 * max(1, len(idx_dim)))(*(idx_dim or (1,)))
    log_arr = (double * max(1, len(idx_log2)))(*(idx_log2 or (0.0,)))
    out_arr = (uint8 * max(1, len(idx_is_output)))(*(idx_is_output or (0,)))

    graph = EinpathGraphC(
        n_tensors=n_tensors,
        n_indices=n_indices,
        tensor_ptr=ptr_arr,
        tensor_idx=idx_arr,
        idx_dim=dim_arr,
        idx_log2=log_arr,
        idx_is_output=out_arr,
    )

    w_ptr = None
    w_arr = None
    n_w = RULE_WEIGHT_COUNTS.get(rule_id)
    if n_w is not None:
        if weights is None or len(weights) != n_w:
            raise ValueError(f"linear rule {rule_id} requires exactly {n_w} weights")
        w_arr = (double * n_w)(*(float(x) for x in weights))
        w_ptr = w_arr

    left = (int32 * (n_tensors - 1))()
    right = (int32 * (n_tensors - 1))()
    result = EinpathOutC()

    rc = lib.einpath_eval(
        ctypes.byref(graph),
        int(mode),
        int(rule_id),
        w_ptr,
        int(max_restarts),
        int(reconf_k),
        int(reconf_sweeps),
        float(max_time_ms),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        int(flags),
        left,
        right,
        ctypes.byref(result),
    )
    if rc != EINPATH_OK:
        reason = ERROR_NAMES.get(rc, f"error code {rc}")
        if rc in CAPACITY_ERRORS:
            raise EngineCapacityError(f"einpath C99 engine failed: {reason}")
        raise RuntimeError(f"einpath C99 engine failed: {reason}")
    ssa_path = [(int(left[i]), int(right[i])) for i in range(n_tensors - 1)]
    return ssa_path, result


__all__ = [
    "ABI_VERSION",
    "CAPACITY_ERRORS",
    "EINPATH_ERR_WORK_LIMIT",
    "EINPATH_OK",
    "FLAG_GUARD_ONLY",
    "FLAG_NO_INCREMENTAL",
    "MAX_ADJ_PAIRS",
    "MAX_INDICES",
    "MAX_PAIR_INCIDENCE",
    "MAX_TENSORS",
    "MAX_WORK_ESTIMATE",
    "MODE_MULTISTART",
    "MODE_SINGLE",
    "RULE_COMPACT",
    "RULE_LINEAR",
    "RULE_LINEAR_X",
    "RULE_PRIMARY",
    "RULE_WEIGHT_COUNTS",
    "EinpathOutC",
    "EngineCapacityError",
    "engine_limits",
    "get_c_lib",
    "last_c_lib_error",
    "run_c_engine",
]
