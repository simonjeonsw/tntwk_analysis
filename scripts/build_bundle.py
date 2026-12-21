"""Bundle all repository code, configs, map tree, tests, and key docs into a single .txt for Web AI handoff.

Usage:
    python scripts/build_bundle.py
    python scripts/build_bundle.py --out data/reports/LOTTO_ANALYTICS_OS_BUNDLE.txt --no-ssot-docs
"""

from __future__ import annotations

import argparse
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
)

# Large machine-generated JSON dumps (keep .md reports + small configs)
EXCLUDE_EXACT_PATHS = {
    "data/reports/verified_facts.json",
    "data/reports/stage2_truth_and_crowd_report_kr_lotto645.json",
    "data/reports/stage2_truth_and_crowd_report_tw_biglotto649.json",
    "data/reports/stage2_truth_and_crowd_report_tw_superlotto638.json",
    "data/reports/stage3_plugin_benchmark.json",
    "data/reports/stage4_arena_report.json",
    "data/reports/phase1_qa_report_kr_lotto645.json",
    "data/reports/phase1_qa_report_tw_biglotto649.json",
    "data/reports/phase1_qa_report_tw_superlotto638.json",
    "data/reports/prediction_report_kr_lotto645_next_after_1255_mode_c.json",
    "data/reports/prediction_report_tw_biglotto649_next_after_115115_mode_c.json",
    "data/reports/prediction_report_tw_superlotto638_next_after_115102_mode_c.json",
    "data/reports/watchdog_report_kr_lotto645.json",
    "data/reports/watchdog_report_tw_biglotto649.json",
    "data/reports/watchdog_report_tw_superlotto638.json",
}


def build_tree(root: Path, max_depth: int = 6) -> str:
    """Render clean ASCII directory tree excluding heavy/cache directories."""
    lines = [f"{root.name}/"]

    def _walk(directory: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        entries = sorted(
            [
                p
                for p in directory.iterdir()
                if p.name not in EXCLUDE_DIRS
                and p.name != ".gitkeep"
                and not (p.is_file() and p.suffix.lower() in EXCLUDE_EXTS)
            ],
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        for idx, entry in enumerate(entries):
            is_last = idx == len(entries) - 1
            connector = "└── " if is_last else "├── "
            rel = entry.relative_to(root).as_posix()
            if entry.is_dir():
                lines.append(f"{prefix}{connector}{entry.name}/")
                # Do not recurse into heavy data binary folders
                if rel in ("data/raw", "data/processed", "data/exhaustive"):
                    lines.append(f"{prefix}{'    ' if is_last else '│   '}└── <binary/raw artifacts omitted>")
                    continue
                ext = "    " if is_last else "│   "
                _walk(entry, prefix + ext, depth + 1)
            else:
                lines.append(f"{prefix}{connector}{entry.name}")

    _walk(root, "", 1)
    return "\n".join(lines)


def collect_files(
    root: Path,
    include_ssot_docs: bool = True,
    include_reports: bool = True,
    out_path: Path | None = None,
) -> list[Path]:
    """Collect all relevant text/code/config files in deterministic order."""
    selected: list[Path] = []
    out_resolved = out_path.resolve() if out_path else None

    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not path.is_file():
            continue
        if out_resolved is not None and path.resolve() == out_resolved:
            continue
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if path.name == ".gitkeep" or path.suffix.lower() in EXCLUDE_EXTS:
            continue

        rel = path.relative_to(root).as_posix()
        if any(rel.startswith(pref) for pref in EXCLUDE_RELATIVE_PREFIXES):
            continue
        if rel in EXCLUDE_EXACT_PATHS:
            continue
        if not include_reports and rel.startswith("data/reports/"):
            continue
        if not include_ssot_docs and rel.startswith("docs/0"):
            continue
        if rel.endswith("_BUNDLE.txt"):
            continue

        selected.append(path)

    # Order logically: root meta -> configs -> docs -> src -> scripts -> tests -> data/reports & ledger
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
    return selected


def build_bundle(
    root: Path,
    out_file: Path,
    include_ssot_docs: bool = True,
    include_reports: bool = True,
) -> dict[str, int | str]:
    tree_str = build_tree(root)
    files = collect_files(
        root,
        include_ssot_docs=include_ssot_docs,
        include_reports=include_reports,
        out_path=out_file,
    )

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

    header = "\n".join(
        [
            "=" * 80,
            "LOTTO-ANALYTICS-OS — COMPLETE CODE, CONFIG & ARCHITECTURE BUNDLE FOR WEB AI",
            "=" * 80,
            f"Generated UTC : {datetime.now(timezone.utc).isoformat()}",
            f"Files Included: {len(files)}",
            f"Total Lines   : {total_lines:,}",
            f"Total Size    : {total_bytes:,} bytes (~{total_bytes // 4:,} est. tokens)",
            f"Include SSOT  : {include_ssot_docs}",
            f"Include Report: {include_reports}",
            "",
            "-" * 80,
            "REPOSITORY MAP TREE",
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a single .txt bundle of all code, configs, map tree, and docs for Web AI handoff."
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
