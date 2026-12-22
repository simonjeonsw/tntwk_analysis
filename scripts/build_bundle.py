"""Bundle all repository code, configs, exact map tree, tests, and docs into a single .txt for Web AI handoff.

v1.2 Hardening (P2-02):
  - Uses ONE unified inclusion predicate for BOTH the Repository Map Tree and File Payloads so
    tree entries and bundled files are guaranteed 100% identical (zero mismatch).
  - Emits an explicit INCLUDED / OMITTED manifest header.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}

EXCLUDE_EXTS = {
    ".parquet",
    ".db",
    ".wal",
    ".pyc",
    ".pyo",
    ".zip",
    ".gz",
    ".png",
    ".jpg",
    ".jpeg",
    ".bin",
}

EXCLUDE_RELATIVE_PREFIXES = (
    "data/raw/",
    "data/processed/",
    "data/exhaustive/",
    "data/ledger/blind_salts/",
)


def classify_file(
    path: Path,
    root: Path,
    include_ssot_docs: bool = True,
    include_reports: bool = True,
    out_resolved: Path | None = None,
) -> tuple[bool, str]:
    """Single source-of-truth include/exclude predicate shared by tree & payload builder."""
    if not path.is_file():
        return False, "not_a_file"
    if out_resolved is not None and path.resolve() == out_resolved:
        return False, "output_bundle_self"
    if any(part in EXCLUDE_DIRS for part in path.parts):
        return False, "excluded_dir"
    if path.name == ".gitkeep":
        return False, "gitkeep"
    if path.suffix.lower() in EXCLUDE_EXTS:
        return False, "binary_artifact_ext"

    rel = path.relative_to(root).as_posix()
    if any(rel.startswith(pref) for pref in EXCLUDE_RELATIVE_PREFIXES):
        return False, "runtime_data_dir"
    if rel.endswith("_BUNDLE.txt"):
        return False, "existing_bundle_txt"
    if rel.startswith("data/reports/") and rel.endswith(".json") and rel not in (
        "data/reports/reconciliation_diff_report.json",
        "data/reports/plugin_registry_inventory.json",
    ):
        return False, "large_generated_json_report"
    if not include_reports and rel.startswith("data/reports/"):
        return False, "reports_excluded_by_flag"
    if not include_ssot_docs and rel.startswith("docs/0"):
        return False, "ssot_docs_excluded_by_flag"

    return True, "included"


def collect_files_with_manifest(
    root: Path,
    include_ssot_docs: bool = True,
    include_reports: bool = True,
    out_path: Path | None = None,
) -> tuple[list[Path], dict[str, int]]:
    """Collect included files and omitted-reason counts via the single shared classifier."""
    selected: list[Path] = []
    omitted_counts: Counter[str] = Counter()
    out_resolved = out_path.resolve() if out_path else None

    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not path.is_file():
            continue
        ok, reason = classify_file(
            path,
            root,
            include_ssot_docs=include_ssot_docs,
            include_reports=include_reports,
            out_resolved=out_resolved,
        )
        if ok:
            selected.append(path)
        else:
            omitted_counts[reason] += 1

    def _sort_key(p: Path) -> tuple[int, str]:
        rel = p.relative_to(root).as_posix()
        if "/" not in rel:
            return (0, rel)
        if rel.startswith("configs/"):
            return (1, rel)
        if rel.startswith("docs/"):
            return (2, rel)
        if rel.startswith("src/core/"):
            return (3, rel)
        if rel.startswith("src/"):
            return (4, rel)
        if rel.startswith("scripts/"):
            return (5, rel)
        if rel.startswith("tests/"):
            return (6, rel)
        return (7, rel)

    selected.sort(key=_sort_key)
    return selected, dict(sorted(omitted_counts.items()))


def build_tree_from_files(root: Path, files: list[Path]) -> str:
    """Render exact ASCII tree strictly from the included file list (100% parity with payloads)."""
    tree: dict[str, dict | None] = {}
    for fp in files:
        parts = fp.relative_to(root).parts
        cur = tree
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})  # type: ignore[assignment]
        cur[parts[-1]] = None

    lines = [f"{root.name}/"]

    def _render(node: dict[str, dict | None], prefix: str) -> None:
        items = sorted(node.items(), key=lambda kv: (kv[1] is None, kv[0].lower()))
        for idx, (name, child) in enumerate(items):
            is_last = idx == len(items) - 1
            connector = "└── " if is_last else "├── "
            if child is not None:
                lines.append(f"{prefix}{connector}{name}/")
                _render(child, prefix + ("    " if is_last else "│   "))
            else:
                lines.append(f"{prefix}{connector}{name}")

    _render(tree, "")
    return "\n".join(lines)


def build_bundle(
    root: Path,
    out_file: Path,
    include_ssot_docs: bool = True,
    include_reports: bool = True,
) -> dict[str, int | str | dict[str, int]]:
    files, omitted_counts = collect_files_with_manifest(
        root,
        include_ssot_docs=include_ssot_docs,
        include_reports=include_reports,
        out_path=out_file,
    )
    tree_str = build_tree_from_files(root, files)

    sections: list[str] = []
    total_lines = 0
    total_bytes = 0

    for fp in files:
        rel = fp.relative_to(root).as_posix()
        try:
            content = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = fp.read_text(encoding="utf-8", errors="replace")
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        n_bytes = len(content.encode("utf-8"))
        total_lines += n_lines
        total_bytes += n_bytes

        bar = "=" * 80
        sections.append(
            f"{bar}\nFILE: {rel} ({n_bytes:,} bytes | {n_lines:,} lines)\n{bar}\n{content.rstrip()}\n"
        )

    omitted_lines = [f"  - {reason}: {cnt} file(s)" for reason, cnt in omitted_counts.items()]
    header = "\n".join(
        [
            "=" * 80,
            "LOTTO-ANALYTICS-OS — AI SOURCE & AUDIT HANDOFF BUNDLE (RUNTIME BINARY ARTIFACTS EXCLUDED)",
            "=" * 80,
            f"Generated UTC  : {datetime.now(timezone.utc).isoformat()}",
            f"Files Included : {len(files)} (100% matched to Repository Map Tree below)",
            f"Total Lines    : {total_lines:,}",
            f"Total Size     : {total_bytes:,} bytes (~{total_bytes // 4:,} est. tokens)",
            f"Include SSOT   : {include_ssot_docs}",
            f"Include Reports: {include_reports}",
            "Omitted Summary:",
            *(omitted_lines or ["  - none"]),
            "",
            "-" * 80,
            "INCLUDED FILES REPOSITORY MAP TREE (EXACT 1:1 PARITY WITH PAYLOADS)",
            "-" * 80,
            tree_str,
            "",
        ]
    )

    full_text = header + "\n" + "\n".join(sections)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(full_text, encoding="utf-8")

    return {
        "output_path": str(out_file),
        "file_count": len(files),
        "total_lines": total_lines,
        "output_bytes": len(full_text.encode("utf-8")),
        "est_tokens": len(full_text.encode("utf-8")) // 4,
        "omitted_counts": omitted_counts,
        "included_rel_paths": [f.relative_to(root).as_posix() for f in files],  # type: ignore[dict-item]
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a single .txt handoff bundle of code, configs, exact tree, and docs for Web AI."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/reports/LOTTO_ANALYTICS_OS_BUNDLE.txt"),
        help="Output .txt path (default: data/reports/LOTTO_ANALYTICS_OS_BUNDLE.txt)",
    )
    parser.add_argument(
        "--no-ssot-docs",
        action="store_true",
        help="Exclude docs/00..09 to make a smaller code+config-only bundle",
    )
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="Exclude data/reports/*.md summaries",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_path = args.out if args.out.is_absolute() else (root / args.out)
    stats = build_bundle(
        root=root,
        out_file=out_path,
        include_ssot_docs=not args.no_ssot_docs,
        include_reports=not args.no_reports,
    )
    print(
        f"[build_bundle] Wrote {stats['output_path']} | "
        f"files={stats['file_count']}, lines={stats['total_lines']:,}, "
        f"size={stats['output_bytes']:,} bytes (~{stats['est_tokens']:,} tokens)"
    )


if __name__ == "__main__":
    main()
