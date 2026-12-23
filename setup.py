"""Build script for compiling the optional C99 contraction engine into a ctypes shared library."""

from __future__ import annotations

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildCTypesLib(build_ext):
    """Build a plain ABI-agnostic C99 shared library loaded via ctypes (no Python C-API required)."""

    def get_export_symbols(self, ext: Extension) -> list[str]:
        return []

    def get_ext_filename(self, ext_name: str) -> str:
        parts = ext_name.split(".")
        if sys.platform == "win32":
            suffix = ".dll"
        elif sys.platform == "darwin":
            suffix = ".dylib"
        else:
            suffix = ".so"
        return os.path.join(*parts[:-1], parts[-1] + suffix)

    def build_extension(self, ext: Extension) -> None:
        if self.compiler.compiler_type == "msvc":
            ext.extra_compile_args = ["/O2"]
            ext.libraries = []
        else:
            ext.extra_compile_args = [
                "-O3",
                "-std=c99",
                "-ffp-contract=off",
                "-D_POSIX_C_SOURCE=200809L",
            ]
            ext.libraries = ["m"]
        super().build_extension(ext)


ext_modules = []
if os.environ.get("EINPATH_PURE_PYTHON", "").lower() not in {"1", "true", "yes"}:
    ext_modules.append(
        Extension(
            "einpath._libeinpath",
            sources=["src/einpath/_c_src/einpath_engine.c"],
            optional=True,
        )
    )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildCTypesLib},
)
