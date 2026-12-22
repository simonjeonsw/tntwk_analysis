"""Unified Typer CLI Entrypoint for LOTTO-ANALYTICS-OS (Modes A-E, Ledger & Stage 5 Weekly Cycle)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import yaml

from src.core.canonical_models import ExperimentManifest
from src.core.game_spec import load_all_game_specs
from src.core.storage import StorageManager
from src.generator.commit_ledger import CommitRevealLedger
from src.ingestion.run_stage1_ingest import run_stage1_ingestion
from src.modes.mode_a_anticrowd import ModeAAntiCrowdEV
from src.modes.mode_b_hypothesis_lab import ModeBHypothesisLab
from src.modes.mode_c_hybrid_mixture import ModeCHybridMixture
from src.modes.mode_d_rng_watchdog import ModeDRngWatchdog
from src.modes.mode_e_parallel_arena import ModeEParallelArena
from src.qa.contract_gate import run_all_qa_gates

app = typer.Typer(
    name="lotto-os",
    help="LOTTO-ANALYTICS-OS: Dual-Core Multi-Lottery Analytics, Crowd-EV & Hypothesis Sandbox CLI",
)

MODE_MAP = {
    "MODE_A": ModeAAntiCrowdEV,
    "MODE_B": ModeBHypothesisLab,
    "MODE_C": ModeCHybridMixture,
    "MODE_D": ModeDRngWatchdog,
    "MODE_E": ModeEParallelArena,
}


def _load_manifest(preset_path: str | Path) -> ExperimentManifest:
    raw = yaml.safe_load(Path(preset_path).read_text(encoding="utf-8"))
    return ExperimentManifest.model_validate(raw)


@app.command("run-preset")
def run_preset(
    preset: Path = typer.Argument(..., help="Path to YAML experiment manifest in configs/experiments/"),
    commit: bool = typer.Option(False, "--commit", help="Append pre-draw SHA-256 COMMIT to ledger"),
) -> None:
    """Execute any YAML experiment preset (MODE_A through MODE_E)."""
    manifest = _load_manifest(preset)
    if commit:
        manifest.extra["commit_to_ledger"] = True
    specs = load_all_game_specs("configs/games")
    games = [specs[g] for g in manifest.games if g in specs]
    storage = StorageManager("data/processed/lottery_master.db")
    mode_cls = MODE_MAP[manifest.mode_id]
    artifacts = mode_cls().run(manifest, games, storage)
    for art in artifacts:
        typer.echo(
            f"[{art.manifest.mode_id}] {art.manifest.game_id}: status={art.status.value} "
            f"report={art.report_markdown_path} commit={art.commit_entry_hash}"
        )


@app.command("watchdog")
def watchdog(
    game: Optional[str] = typer.Option(None, help="Single game_id or omit for all 3 games"),
    seed: int = typer.Option(2026122100, help="Master random seed"),
) -> None:
    """Run MODE_D RNG Watchdog & Regime Monitor."""
    specs = load_all_game_specs("configs/games")
    target = [specs[game]] if game else [specs[g] for g in ("kr_lotto645", "tw_biglotto649", "tw_superlotto638")]
    manifest = ExperimentManifest(
        experiment_id="cli_watchdog",
        mode_id="MODE_D",
        games=[g.game_id for g in target],
        master_seed=seed,
    )
    storage = StorageManager("data/processed/lottery_master.db")
    arts = ModeDRngWatchdog().run(manifest, target, storage)
    for art in arts:
        me = art.metrics["main_eprocess"]
        pool_e = me.get("pool_mixture_e_current", me.get("max_e_value"))
        typer.echo(
            f"[WATCHDOG] {art.manifest.game_id}: {art.metrics['overall_status']} "
            f"(poolMixE={pool_e}, rawMaxE={me['max_e_value']}) -> {art.report_markdown_path}"
        )


@app.command("verify-ledger")
def verify_ledger(
    ledger_path: Path = typer.Option(Path("data/ledger/commit_ledger.jsonl"), help="Ledger JSONL path"),
) -> None:
    """Verify hash-chain integrity and pre-draw timestamps of commit_ledger.jsonl."""
    ledger = CommitRevealLedger(ledger_path)
    res = ledger.verify_ledger()
    typer.echo(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["valid"]:
        raise typer.Exit(code=1)


@app.command("weekly-cycle")
def weekly_cycle(
    preset: Path = typer.Option(
        Path("configs/experiments/preset_hybrid_balanced.yaml"),
        help="Generation preset for weekly pre-draw predictions",
    ),
    commit: bool = typer.Option(True, "--commit/--no-commit", help="Write pre-draw SHA-256 COMMIT"),
    skip_ingest: bool = typer.Option(False, "--skip-ingest", help="Skip live HTTP incremental scrape"),
    ledger_path: Path = typer.Option(
        Path("data/ledger/commit_ledger.jsonl"), help="Commit-Reveal Ledger JSONL path"
    ),
) -> None:
    """Stage 5 Weekly Automated Pipeline: Ingest -> QA G1-G8 -> Watchdog -> Fail-Closed Reveal -> New Commit."""
    if not skip_ingest:
        typer.echo("[Stage 5] Step 1: Running incremental 3-game ingestion...")
        run_stage1_ingestion()

    typer.echo("[Stage 5] Step 2: Running G1-G8 Data Quality Contract Gates...")
    qa_summary = run_all_qa_gates()
    for gid, st in qa_summary.items():
        if not st["data_integrity_pass"]:
            typer.echo(f"[ERROR] QA Data Integrity Gate FAILED for {gid}! Halting weekly cycle.")
            raise typer.Exit(code=1)

    typer.echo("[Stage 5] Step 3: Running MODE_D RNG Watchdog...")
    watchdog()

    typer.echo("[Stage 5] Step 4: Verifying Commit-Reveal Ledger (fail-closed) & auto-scoring completed draws...")
    ledger = CommitRevealLedger(ledger_path)
    v = ledger.verify_ledger()
    typer.echo(f"  Ledger valid={v['valid']}, entries={v['entry_count']}, tip={v['tip_hash'][:12]}...")
    if not v["valid"]:
        typer.echo(f"[ERROR] Commit-Reveal Ledger integrity FAILED: {v['errors']}. Aborting fail-closed!")
        raise typer.Exit(code=1)

    # Auto-reveal any pending COMMIT whose exact target_official_draw_id now exists in DB
    storage = StorageManager("data/processed/lottery_master.db")
    specs = load_all_game_specs("configs/games")
    entries = ledger.read_entries()
    revealed_ids = {e.get("commit_entry_id") for e in entries if e.get("entry_type") == "REVEAL_SCORE"}
    for e in entries:
        if e.get("entry_type") == "COMMIT" and e["entry_id"] not in revealed_ids:
            gid = e["game_id"]
            if gid not in specs:
                continue
            draws = storage.load_draws(gid, include_special_events=False)
            match = next(
                (d for d in draws if str(d.official_draw_id) == str(e["target_official_draw_id"])),
                None,
            )
            if match is not None:
                if e.get("privacy_mode") == "PLAINTEXT" or ledger.load_blind_payload(e["entry_id"]) is not None:
                    tiers = [t for t in storage.load_prize_tiers(gid) if t.draw_seq == match.draw_seq]
                    rev = ledger.reveal_and_score_commit(e["entry_id"], match, specs[gid], prize_tiers=tiers)
                    typer.echo(f"  [REVEAL] Scored {e['entry_id']} (draw {match.official_draw_id}) -> payout={rev['total_payout_local']}")

    typer.echo(f"[Stage 5] Step 5: Generating new pre-draw predictions via {preset}...")
    run_preset(preset=preset, commit=commit)
    typer.echo("[Stage 5] Weekly cycle complete.")


if __name__ == "__main__":
    app()
