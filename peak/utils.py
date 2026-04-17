from __future__ import annotations

import json
import re
import subprocess
import importlib
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def utc_timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def status(message: str) -> None:
    timestamp = datetime.utcnow().strftime("%H:%M:%S")
    print(f"[PEAK {timestamp} UTC] {message}", flush=True)


def load_dotenv_file(path: Path) -> list[str]:
    loaded_keys: list[str] = []
    if not path.exists():
        return loaded_keys
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded_keys.append(key)
    return loaded_keys


def local_cuda_available() -> tuple[bool, str | None]:
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        return False, "PyTorch is not installed in the current Python environment."
    try:
        import torch
    except Exception as exc:
        return False, f"PyTorch import failed: {exc}"
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() returned False."
        if torch.cuda.device_count() < 1:
            return False, "No CUDA devices were detected."
    except Exception as exc:
        return False, f"CUDA capability check failed: {exc}"
    return True, None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def extract_first_code_block(text: str) -> str:
    match = CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def sanitize_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "artifact"


def stable_error_signature(message: str | None) -> str:
    if not message:
        return "unknown"
    message = re.sub(r"/[^\\s:]+", "<path>", message)
    message = re.sub(r"line \d+", "line <n>", message)
    message = re.sub(r"\b\d+\b", "<n>", message)
    message = re.sub(r"\s+", " ", message).strip()
    return message[:240]


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Exception):
        return f"{type(value).__name__}: {value}"
    return value


def dump_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_json_command(command: list[str], cwd: Path | None = None) -> dict[str, Any]:
    proc = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        check=False,
    )
    combined = "\n".join(part for part in [proc.stdout, proc.stderr] if part)
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            payload = json.loads(line)
            if isinstance(payload, dict):
                payload.setdefault("bridge_returncode", proc.returncode)
                return payload
        except json.JSONDecodeError:
            continue
    return {
        "ok": False,
        "bridge_returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "error_type": "bridge_parse_error",
        "error_message": "Bridge command did not emit a JSON object.",
    }
