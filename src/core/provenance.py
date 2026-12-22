"""Real provenance hashing utilities (git HEAD + dirty state, DB/Parquet manifest, runtime env)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


KEY_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "duckdb",
    "pydantic",
    "PyYAML",
    "scikit-learn",
    "statsmodels",
    "networkx",
    "typer",
)


def get_git_commit_sha(repo_root: str | Path = ".") -> str:
    """Return real git HEAD commit SHA (appending '-dirty' if working tree has uncommitted edits)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{sha}-dirty" if status else sha
    except Exception:
        return "NO_GIT_REPO"


def compute_env_hash() -> str:
    """Deterministic SHA-256 of Python major.minor.micro and core scientific package versions."""
    versions: dict[str, str] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    }
    for pkg in KEY_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"
    payload = json.dumps(versions, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_data_snapshot_sha256(
    db_path: str | Path = "data/processed/lottery_master.db",
    exhaustive_dir: str | Path = "data/exhaustive",
) -> str:
    """Deterministic SHA-256 of DuckDB draw/tier counts & latest IDs plus Exhaustive Parquet schemas/row counts."""
    manifest: dict[str, Any] = {"db_games": {}, "exhaustive_parquets": {}}
    db_p = Path(db_path)
    if db_p.exists():
        try:
            import duckdb

            con = duckdb.connect(str(db_p), read_only=True)
            try:
                rows = con.execute(
                    """
                    SELECT game_id, COUNT(*) AS n_draws,
                           MIN(official_draw_id) AS first_id,
                           MAX(official_draw_id) AS last_id,
                           MAX(draw_date) AS last_date
                    FROM draws
                    WHERE NOT is_special_event
                    GROUP BY game_id
                    ORDER BY game_id
                    """
                ).fetchall()
                for gid, n_draws, first_id, last_id, last_date in rows:
                    manifest["db_games"][str(gid)] = {
                        "n_draws": int(n_draws),
                        "first_id": str(first_id),
                        "last_id": str(last_id),
                        "last_date": str(last_date),
                    }
                t_rows = con.execute(
                    "SELECT game_id, COUNT(*) FROM draw_prize_tiers GROUP BY game_id ORDER BY game_id"
                ).fetchall()
                for gid, n_tiers in t_rows:
                    manifest["db_games"].setdefault(str(gid), {})["n_prize_tiers"] = int(n_tiers)
            finally:
                con.close()
        except Exception as exc:
            manifest["db_error"] = str(exc)

    ex_dir = Path(exhaustive_dir)
    if ex_dir.exists():
        try:
            import pyarrow.parquet as pq

            for pf in sorted(ex_dir.glob("*.parquet")):
                meta = pq.read_metadata(pf)
                manifest["exhaustive_parquets"][pf.name] = {
                    "num_rows": int(meta.num_rows),
                    "num_columns": int(meta.num_columns),
                    "size_bytes": int(pf.stat().st_size),
                }
        except Exception as exc:
            manifest["parquet_error"] = str(exc)

    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
