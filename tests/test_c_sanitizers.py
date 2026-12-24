"""Memory-safety tests: build tests/c/engine_sanitizer_test.c with AddressSanitizer and
UndefinedBehaviorSanitizer and run its test groups (allocation failures, dense shapes, limits).

The full engine runs at the limits take about 100 seconds under the sanitizers, so that group
runs only when EINPATH_SLOW_TESTS=1 is set.

Copyright 2026 Blake Jacobs
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent / "c" / "engine_sanitizer_test.c"
FLAGS = ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
         "-fno-sanitize-recover=all", "-Wall", "-Wextra", "-Werror"]


@pytest.fixture(scope="module")
def sanitizer_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not sys.platform.startswith("linux"):
        pytest.skip("sanitizer tests run on Linux only")
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    exe = tmp_path_factory.mktemp("sanitizers") / "engine_sanitizer_test"
    proc = subprocess.run([cc, *FLAGS, str(SRC), "-lm", "-o", str(exe)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if "sanitize" in proc.stderr or "asan" in proc.stderr or "ubsan" in proc.stderr:
            pytest.skip(f"sanitizer runtime unavailable: {proc.stderr[:200]}")
        pytest.fail(f"sanitizer test failed to compile:\n{proc.stderr}")
    return exe


def _run(exe: Path, *groups: str, timeout: float) -> str:
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=1", UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")
    proc = subprocess.run([str(exe), *groups], capture_output=True, text=True, timeout=timeout, env=env, check=False)
    assert proc.returncode == 0, f"{proc.stdout[-6000:]}\n{proc.stderr[-6000:]}"
    assert "ALL OK" in proc.stdout and "FAIL " not in proc.stdout
    return proc.stdout


def test_every_allocation_failure_is_clean_under_sanitizers(sanitizer_binary: Path) -> None:
    out = _run(sanitizer_binary, "faults", timeout=600)
    assert out.count("ok   faults") == 36  # 3 graphs x 4 rules x 3 search modes


def test_dense_shapes_are_rejected_quickly_under_sanitizers(sanitizer_binary: Path) -> None:
    out = _run(sanitizer_binary, "dense", timeout=300)
    assert out.count("ok   dense") == 16


def test_limits_under_sanitizers(sanitizer_binary: Path) -> None:
    out = _run(sanitizer_binary, "limits", timeout=300)
    assert out.count("ok   limits") == 6


@pytest.mark.skipif(not os.environ.get("EINPATH_SLOW_TESTS"), reason="set EINPATH_SLOW_TESTS=1 to run")
def test_full_engine_runs_at_the_limits_under_sanitizers(sanitizer_binary: Path) -> None:
    out = _run(sanitizer_binary, "boundary", timeout=1800)
    assert out.count("ok   boundary") == 5
