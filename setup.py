"""
setup.py — Build and install dynamic_quant as a standalone Python package.

Two-phase build:
  1. Pipeline B: bash csrc/build_dq_ops.sh -> compiles AscendC kernel -> .run installer -> _cann_ops_custom/
  2. Pipeline A: CMake -> compiles torch_binding.cpp -> dq_ops_C.so (pybind11 extension)
"""

import os
import shutil
import subprocess
import sys
from sysconfig import get_paths

from setuptools import Command, Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def _get_soc_version():
    """Detect SOC_VERSION from environment or npu-smi."""
    soc = os.environ.get("SOC_VERSION", "")
    if soc:
        return soc
    try:
        output = subprocess.check_output(
            ["npu-smi", "info", "-l"], stderr=subprocess.DEVNULL
        ).decode().strip().split("\n")
        for line in output:
            line = " ".join(line.split())
            if "Chip Name" in line:
                chip = line.split(":")[-1].strip().lower()
                if "910" in chip:
                    return "ascend910b1"
                elif "310" in chip:
                    return "ascend310p1"
                elif "950" in chip:
                    return "ascend950"
        return "ascend910b1"
    except Exception:
        return "ascend910b1"


def _get_ascend_home():
    for path in [
        os.environ.get("ASCEND_HOME_PATH", ""),
        "/usr/local/Ascend/ascend-toolkit/latest",
    ]:
        if path and os.path.isdir(path):
            return path
    raise RuntimeError(
        "Cannot find ASCEND_HOME_PATH. Please set the environment variable."
    )


def _get_torch_npu_path():
    try:
        result = subprocess.check_output(
            [sys.executable, "-c", "import torch_npu; print(torch_npu.__path__[0])"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return result
    except Exception:
        try:
            result = subprocess.check_output(
                ["python3", "-m", "pip", "show", "torch-npu"],
                stderr=subprocess.DEVNULL,
            ).decode()
            for line in result.split("\n"):
                if line.startswith("Location:"):
                    return line.split(":")[1].strip() + "/torch_npu"
        except Exception:
            pass
    raise RuntimeError("Cannot find torch_npu. Please install torch-npu first.")


# ---------------------------------------------------------------------------
# Custom build commands
# ---------------------------------------------------------------------------

class CMakeExtension(Extension):
    def __init__(self, name: str, cmake_lists_dir: str = ".") -> None:
        super().__init__(name, sources=[], py_limited_api=False)
        self.cmake_lists_dir = os.path.abspath(cmake_lists_dir)


class build_custom_ops(Command):
    """Step 1: Build CANN custom operator package (Pipeline B)."""
    description = "Build CANN custom operator package via build_dq_ops.sh"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        soc = _get_soc_version()
        script = os.path.join(ROOT_DIR, "csrc", "build_dq_ops.sh")
        print(f"[build_custom_ops] Running: bash {script} {soc}")
        try:
            subprocess.check_call(["bash", script, soc])
        except subprocess.CalledProcessError as e:
            print(f"[build_custom_ops] Error: {e}")
            raise SystemExit(e.returncode)


class cmake_build_ext(build_ext):
    """Step 2: Build pybind11 Python extension (Pipeline A)."""

    def run(self):
        # ---- 2a. Run Pipeline B first ----
        self.run_command("build_custom_ops")

        # ---- 2b. CMake configure & build ----
        build_temp = os.path.join(ROOT_DIR, "build")
        os.makedirs(build_temp, exist_ok=True)

        soc = _get_soc_version()
        ascend_home = _get_ascend_home()
        torch_npu_path = _get_torch_npu_path()
        python_exe = sys.executable

        try:
            pybind11_cmake = (
                subprocess.check_output([python_exe, "-m", "pybind11", "--cmakedir"])
                .decode()
                .strip()
            )
        except subprocess.CalledProcessError:
            raise RuntimeError("pybind11 not found. Install with: pip install pybind11")

        install_path = os.path.join(ROOT_DIR, self.build_lib, "dq_ops")
        os.makedirs(install_path, exist_ok=True)

        cmake_args = [
            "cmake",
            ROOT_DIR,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={install_path}",
            f"-DCMAKE_PREFIX_PATH={pybind11_cmake}",
            f"-DSOC_VERSION={soc}",
            f"-DASCEND_HOME_PATH={ascend_home}",
            f"-DTORCH_NPU_PATH={torch_npu_path}",
            f"-DPYTHON_EXECUTABLE={python_exe}",
            f"-DPYTHON_INCLUDE_PATH={get_paths()['include']}",
        ]

        print(f"[cmake_build_ext] Configuring...")
        subprocess.check_call(cmake_args, cwd=build_temp)

        num_jobs = os.environ.get("MAX_JOBS", str(os.cpu_count() or 4))
        print(f"[cmake_build_ext] Building (jobs={num_jobs})...")
        subprocess.check_call(
            ["cmake", "--build", ".", "-j", num_jobs], cwd=build_temp
        )

        print("[cmake_build_ext] Installing...")
        subprocess.check_call(["cmake", "--install", "."], cwd=build_temp)

        # ---- 2c. Copy _cann_ops_custom to build_lib ----
        src_cann = os.path.join(ROOT_DIR, "dq_ops", "_cann_ops_custom")
        dst_cann = os.path.join(self.build_lib, "dq_ops", "_cann_ops_custom")
        if os.path.exists(src_cann):
            if os.path.exists(dst_cann):
                shutil.rmtree(dst_cann)
            shutil.copytree(src_cann, dst_cann)
            print(f"[cmake_build_ext] Copied _cann_ops_custom -> {dst_cann}")

        # ---- 2d. Copy .so files ----
        for root, _, files in os.walk(build_temp):
            for f in files:
                if f.endswith(".so"):
                    src = os.path.join(root, f)
                    dst = os.path.join(self.build_lib, "dq_ops", f)
                    shutil.copy(src, dst)
                    print(f"[cmake_build_ext] Copy: {src} -> {dst}")


# ---------------------------------------------------------------------------
# Package setup
# ---------------------------------------------------------------------------

setup(
    name="dq_ops",
    version="0.1.0",
    author="Ascend Ops Team",
    license="Apache 2.0",
    description="Standalone DynamicQuant operator for Ascend NPU",
    packages=find_packages(exclude=("csrc", "cmake", "docs", "tests*")),
    python_requires=">=3.10",
    ext_modules=[CMakeExtension("dq_ops.dq_ops_C")],
    cmdclass={
        "build_custom_ops": build_custom_ops,
        "build_ext": cmake_build_ext,
    },
)
