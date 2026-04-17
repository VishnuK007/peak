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


def status(message: str) -> None:
    print(f"[setup_venv] {message}", flush=True)


def run(command: list[str], *, cwd: Path | None = None) -> None:
    status("Running: " + " ".join(command))
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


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
