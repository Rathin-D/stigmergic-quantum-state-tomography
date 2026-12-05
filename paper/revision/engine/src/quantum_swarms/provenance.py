"""Capture the executed source, configuration and environment, including dirty changes."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from ._source_paths import original_model_path


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def start_run(output: Path, config):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    base = config.get("base", config)
    write_json(
        output / "evidence.json",
        {
            "kind": "SIMULATED",
            "qubits": base.get("qubits"),
            "protocol": "three_verdict_controls"
            if config.get("kind") == "controls"
            else "stigmergic_global_MPS_reconstruction"
            if base.get("model_backend") == "mps"
            else "budgeted_local_tomography",
            "shots_per_measurement": base.get("shots", config.get("shots_per_local_setting")),
            "synthetic_fixtures": ["exact conflicting Bell reports"]
            if config.get("kind") == "controls"
            else [],
            "note": "Synthetic reports are test fixtures; they are not physical measurement results",
        },
    )
    source_files = {}
    package = Path(__file__).parent
    for path in sorted(package.glob("*.py")):
        relative = Path("source") / "quantum_swarms" / path.name
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        source_files[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if base.get("model_backend") == "mps":
        original = original_model_path()
        target = output / "source/original/model.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original.read_bytes())
        source_files["source/original/model.py"] = hashlib.sha256(original.read_bytes()).hexdigest()
    write_json(
        output / "provenance.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--porcelain"),
            "source_sha256": source_files,
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                p: importlib.metadata.version(p) for p in ("numpy", "scipy", "matplotlib")
            },
            "research_packages": {
                name: importlib.metadata.version(name) for name in ("jax", "optax", "quimb")
            }
            if base.get("model_backend") == "mps"
            else {},
            "config_sha256": hashlib.sha256((output / "config.json").read_bytes()).hexdigest(),
        },
    )


def finish_run(output: Path):
    """Hash every saved artifact after SQLite is closed and plots are complete."""
    write_json(
        output / "checksums.json",
        {
            path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.rglob("*"))
            if path.is_file()
            and path.name != "checksums.json"
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
        },
    )
