"""Run provenance and CSV logging (cross-cutting rules, plan §3).

Every run stores, next to its results: commit hash (and whether the tree was
dirty), config, seed, scenario ID, package versions and the hashes of the
input data files. MLflow is optional; plain CSV/JSON is the default so that
results are diffable and need no server.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from src.data.loader import REPO_ROOT, hash_files

TRACKED_PACKAGES = ("numpy", "pandas", "pytest", "gymnasium", "stable-baselines3",
                    "sb3-contrib", "torch", "ortools", "mlflow", "matplotlib")


def git_state(repo: Path = REPO_ROOT) -> dict[str, object]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain"))}


def package_versions(names=TRACKED_PACKAGES) -> dict[str, str]:
    out = {"python": platform.python_version()}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            pass
    return out


def run_metadata(*, config: dict, data_files, seed: int | None = None,
                 scenario_id: str | None = None) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "config": config,
        "seed": seed,
        "scenario_id": scenario_id,
        "packages": package_versions(),
        "platform": platform.platform(),
        "argv": sys.argv,
        "data_hashes": hash_files(data_files),
        "label": "simulation, synthetic",
    }


def write_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")


def write_csv(path: Path | str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
