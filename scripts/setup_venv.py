from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VENV_DIR = PROJECT_ROOT / ".venv"
BOOTSTRAP_REQUIREMENTS = PROJECT_ROOT / "requirements" / "bootstrap.txt"
DEV_REQUIREMENTS = PROJECT_ROOT / "requirements" / "dev.txt"
NVIDIA_BENCHMARK_REQUIREMENTS = PROJECT_ROOT / "requirements" / "nvidia-benchmark-runtime.txt"
KERNELBENCH_PATH = PROJECT_ROOT / "external" / "KernelBench"
TRITONBENCH_PATH = PROJECT_ROOT / "external" / "tritonbench"


def status(message: str) -> None:
    print(f"[setup_venv] {message}", flush=True)


def run(command: list[str], *, cwd: Path | None = None) -> None:
    status("Running: " + " ".join(command))
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


def module_imports(python_path: Path, module_name: str) -> bool:
    proc = subprocess.run(
        [str(python_path), "-c", f"import {module_name}"],
        cwd=str(PROJECT_ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def venv_pip(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "pip.exe"
    return venv_dir / "bin" / "pip"


def create_venv(venv_dir: Path, python_executable: str, *, force: bool) -> None:
    if force and venv_dir.exists():
        status(f"Removing existing virtual environment at {venv_dir}")
        shutil.rmtree(venv_dir)
    if venv_dir.exists():
        status(f"Virtual environment already exists at {venv_dir}")
        return
    status(f"Creating virtual environment at {venv_dir} using {python_executable}")
    run([python_executable, "-m", "venv", str(venv_dir)], cwd=PROJECT_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reproducible PEAK virtual environment.")
    parser.add_argument("--venv-dir", default=str(DEFAULT_VENV_DIR))
    parser.add_argument("--python", default=sys.executable, help="Python interpreter to use. Prefer Python 3.11.")
    parser.add_argument(
        "--profile",
        choices=["control-plane", "local-nvidia"],
        default="local-nvidia",
        help="Install just PEAK control-plane deps, or install the local NVIDIA CUDA/Triton stack too.",
    )
    parser.add_argument(
        "--pytorch-index-url",
        default="https://download.pytorch.org/whl/cu126",
        help="Official PyTorch wheel index for CUDA-enabled torch installs on Linux.",
    )
    parser.add_argument("--force", action="store_true", help="Delete and recreate the virtual environment.")
    parser.add_argument(
        "--skip-bootstrap-upgrade",
        action="store_true",
        help="Skip installing pinned pip/setuptools/wheel versions.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip the post-install unit test smoke check.",
    )
    parser.add_argument(
        "--skip-gpu-smoke-test",
        action="store_true",
        help="Skip the Triton-on-CUDA smoke test for the local NVIDIA profile.",
    )
    args = parser.parse_args()

    venv_dir = Path(args.venv_dir).resolve()
    requested_python = Path(args.python).resolve()

    status(f"Project root: {PROJECT_ROOT}")
    status(f"Requested interpreter: {requested_python}")
    if sys.version_info[:2] != (3, 11):
        status(
            "Warning: this bootstrap script is running under a Python other than 3.11. "
            "PEAK is tested against Python 3.11."
        )

    create_venv(venv_dir, str(requested_python), force=args.force)
    python_path = venv_python(venv_dir)
    pip_path = venv_pip(venv_dir)

    if not python_path.exists():
        raise RuntimeError(f"Expected virtualenv interpreter at {python_path}, but it was not created.")

    if not args.skip_bootstrap_upgrade:
        run([str(pip_path), "install", "--upgrade", "-r", str(BOOTSTRAP_REQUIREMENTS)], cwd=PROJECT_ROOT)
    else:
        status("Skipping pinned bootstrap tool installation.")

    run(
        [str(pip_path), "install", "--no-build-isolation", "-r", str(DEV_REQUIREMENTS)],
        cwd=PROJECT_ROOT,
    )

    if args.profile == "local-nvidia":
        if not is_linux():
            status(
                "Skipping local NVIDIA GPU package installation because the official Triton+CUDA stack "
                "is only supported by this bootstrap on Linux/WSL. Use Linux/WSL on the target NVIDIA laptop."
            )
        else:
            status("Installing CUDA-enabled PyTorch from the official PyTorch wheel index.")
            run(
                [
                    str(pip_path),
                    "install",
                    "--index-url",
                    args.pytorch_index_url,
                    "torch",
                    "torchvision",
                    "torchaudio",
                ],
                cwd=PROJECT_ROOT,
            )
            if module_imports(python_path, "triton"):
                status("Using the Triton package already provided by the installed PyTorch stack.")
            else:
                status("PyTorch did not provide Triton; installing standalone Triton.")
                run([str(pip_path), "install", "triton"], cwd=PROJECT_ROOT)
            status("Installing PEAK benchmark runtime dependencies.")
            run(
                [str(pip_path), "install", "-r", str(NVIDIA_BENCHMARK_REQUIREMENTS)],
                cwd=PROJECT_ROOT,
            )
            if KERNELBENCH_PATH.exists():
                status(
                    "KernelBench will be imported directly from external/KernelBench/src. "
                    "Skipping pip install because upstream metadata hard-pins Python 3.10."
                )
            else:
                status(f"KernelBench repo not found at {KERNELBENCH_PATH}; local evaluation will fail until added.")
            if TRITONBENCH_PATH.exists():
                status("Installing TritonBench in editable mode without re-resolving dependencies.")
                run(
                    [str(pip_path), "install", "--no-build-isolation", "--no-deps", "-e", str(TRITONBENCH_PATH)],
                    cwd=PROJECT_ROOT,
                )
            else:
                status(f"TritonBench repo not found at {TRITONBENCH_PATH}; skipping editable install.")

            if not args.skip_gpu_smoke_test:
                run([str(python_path), str(PROJECT_ROOT / "scripts" / "verify_triton_stack.py")], cwd=PROJECT_ROOT)
            else:
                status("Skipping Triton CUDA smoke test.")

    if not args.skip_tests:
        run([str(python_path), "-m", "unittest", "discover", "-s", "tests"], cwd=PROJECT_ROOT)
    else:
        status("Skipping test smoke check.")

    status("Virtual environment setup complete.")
    if sys.platform == "win32":
        status(f"Activate with: {venv_dir}\\Scripts\\activate")
    else:
        status(f"Activate with: source {venv_dir}/bin/activate")


if __name__ == "__main__":
    main()
