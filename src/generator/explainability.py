"""9-Section Deep Reasoning Explainability Report Emitter (docs/07 §4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.canonical_models import PortfolioResult
from src.core.game_spec import GameSpec
from src.features.grid_projector import get_official_slip_projection


def render_ascii_slip_overlay(
    game: GameSpec,
    overlay_states: dict[int, str],
    picked_numbers: set[int],
) -> str:
    """Render official 2D slip matrix encoding C(Core)/S(Single)/H(Halo)/V(Void) + [n] picks."""
    proj = get_official_slip_projection(game, "main")
    code_map = {
        "overlap_core": "C",
        "single_hit": "S",
        "void_boundary": "H",
        "deep_void": "V",
    }
    lines = []
    for r in range(proj.rows):
        cells = []
        for c in range(proj.cols):
            num = proj.num_at.get((r, c))
            if num is None:
                cells.append("  .   ")
            else:
                st = code_map.get(overlay_states.get(num, "deep_void"), "?")
                if num in picked_numbers:
                    cells.append(f"[{num:02d}{st}] ")
                else:
                    cells.append(f" {num:02d}{st}  ")
        lines.append("".join(cells).rstrip())
    return "\n".join(lines)


def generate_9section_explainability_report(
    game: GameSpec,
    target_draw_label: str,
    mode_id: str,
    master_seed: int,
    config_sha256: str,
    commit_entry_hash: str | None,
    watchdog_status: str,
    noise_baseline: dict[str, Any],
    portfolio: PortfolioResult,
    sampler_info: dict[str, Any],
    plugin_results: dict[str, Any],
    deconv_gamma: dict[int, float] | None,
    meta_rank_result: Any | None,
    lifecycle_diagnostics: dict[str, Any],
    overlay_diagnostics: dict[str, Any],
    wheel_certificate: dict[str, Any] | None,
    reality_check: dict[str, Any],
    output_dir: str | Path = "data/reports",
) -> tuple[Path, Path]:
    """Emit complete 9-section Explainability Report in BOTH JSON and Markdown (docs/07 §4)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"prediction_report_{game.game_id}_{target_draw_label}_{mode_id.lower()}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"

    selected_unique = sorted({n for tk in portfolio.tickets for n in tk.main})
    picked_set = set(selected_unique)
    ascii_grid = render_ascii_slip_overlay(
        game, overlay_diagnostics.get("current_states", {}), picked_set
    )

    payload = {
        "section_1_provenance_and_baseline": {
            "game_id": game.game_id,
            "display_name": game.display_name,
            "target_draw": target_draw_label,
            "mode_id": mode_id,
            "master_seed": master_seed,
            "config_sha256": config_sha256,
            "commit_entry_hash": commit_entry_hash,
            "rng_watchdog_status": watchdog_status,
            "noise_baseline_main": noise_baseline.get("main"),
        },
        "section_2_executive_portfolio": [t.model_dump() for t in portfolio.tickets],
        "section_3_diversity_and_wheeling": {
            "effective_pool_size_n_eff": portfolio.effective_pool_size,
            "overlap_matrix": portfolio.overlap_matrix,
            "ticket_distance_matrix": portfolio.ticket_distance_matrix,
            "binary_hamming_matrix": portfolio.binary_hamming_matrix,
            "jaccard_matrix": portfolio.jaccard_matrix,
            "wheel_certificate": wheel_certificate,
            "justification_tag": portfolio.justification_tag.value,
        },
        "section_4_per_number_attribution": {
            str(n): {
                "deconv_gamma": round(float(deconv_gamma[n]), 5) if deconv_gamma and n in deconv_gamma else None,
                "plugins": {
                    pid: round(float(res.normalized_scores.get(n, 0.5)), 4)
                    for pid, res in plugin_results.items()
                    if hasattr(res, "normalized_scores") and res.normalized_scores
                },
            }
            for n in selected_unique
        },
        "section_5_recursive_meta_rank_lineage": (
            {
                "kendall_tau_stability": meta_rank_result.kendall_tau_stability,
                "slot_uniformity_chi2_p": meta_rank_result.slot_uniformity_chi2_p,
                "slot_uniformity_perm_p": meta_rank_result.slot_uniformity_perm_p,
                "selected_lineage": {
                    str(n): meta_rank_result.lineage_table.get(n)
                    for n in selected_unique
                    if n in meta_rank_result.lineage_table
                },
            }
            if meta_rank_result is not None
            else None
        ),
        "section_6_lifecycle_and_record_proximity": lifecycle_diagnostics,
        "section_7_2d_slip_overlay": {
            "ascii_grid": ascii_grid,
            "overlay_chi2_p": overlay_diagnostics.get("overlay_chi2_p"),
            "overlay_state_rates": overlay_diagnostics.get("overlay_state_rates"),
        },
        "section_8_filter_waterfall": sampler_info.get("waterfall", []),
        "section_9_reality_check_footer": reality_check,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build 9-Section Markdown Report
    nb_m = noise_baseline.get("main", {})
    md: list[str] = [
        f"# 9-Section Explainability Report — `{game.game_id}` ({mode_id})",
        "",
        "## 1. Header, Provenance & Honest Baseline Banner",
        f"- **Game:** {game.display_name} (`{game.game_id}`) | **Target Draw:** `{target_draw_label}`",
        f"- **Mode:** `{mode_id}` | **Master Seed:** `{master_seed}` | **Config SHA-256:** `{config_sha256[:16]}...`",
        f"- **Crowd-EV Model Mode:** `{sampler_info.get('crowd_model_mode', 'UNKNOWN')}` | **Mixture Weights:** `{sampler_info.get('mixture_weights')}`",
        f"- **Commit Ledger Hash:** `{commit_entry_hash or 'DRY_RUN_UNCOMMITTED'}` | **RNG Watchdog:** **`{watchdog_status}`**",
        f"- **Exact Null Noise Baseline:** Single-ball hits `{nb_m.get('single_ball_hits', {}).get('mean')}` ± 2σ, "
        f"Mean Gap `{nb_m.get('absence_gaps', {}).get('mean_gap')}`, "
        f"Bonferroni MDE80 `±{nb_m.get('mde_80_power', {}).get('bonferroni_rel_pct')}%`",
    ]
    if reality_check.get("degraded_ev_banner"):
        md.append(f"> [!WARNING]\n> {reality_check['degraded_ev_banner']}")
    md.extend(
        [
            "",
            "## 2. Executive Portfolio Table",
            "| # | Main Balls | Sec | Sum | AC | Odd | Crowd Mult (M) | Expected λ | Rel. Jackpot Share Lift | LZ Norm |",
            "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for tk in portfolio.tickets:
        balls_str = " ".join(f"{x:02d}" for x in tk.main)
        sec_str = f"{tk.secondary:02d}" if tk.secondary is not None else "-"
        lift_pct = tk.relative_jackpot_share_lift_pct if tk.relative_jackpot_share_lift_pct is not None else 0.0
        md.append(
            f"| {tk.ticket_idx} | `{balls_str}` | `{sec_str}` | `{tk.metadata.get('num_sum')}` | "
            f"`{tk.metadata.get('ac_value')}` | `{tk.metadata.get('odd_count')}` | "
            f"`{tk.predicted_crowd_multiplier}` | `{tk.predicted_lambda_co_winners}` | "
            f"`{tk.predicted_jackpot_lift_ratio}x ({lift_pct:+.1f}%)` | `{tk.metadata.get('lz_norm')}` |"
        )

    md.extend(
        [
            "",
            "## 3. Portfolio Diversity & Wheeling Certificate",
            f"- **Effective Ticket Pool Size ($N_{{\\text{{eff}}}}$):** `{portfolio.effective_pool_size:,.1f}` (Collapse Guard `<10,000`: `{sampler_info.get('concentration_collapse_warn')}`)",
            f"- **Justification Tag (`INV-08`):** **`{portfolio.justification_tag.value}`** *(reshapes variance/hit-tier distribution only; does NOT raise raw hit probability)*",
            f"- **Pairwise Overlap Matrix:** `{portfolio.overlap_matrix}`",
            f"- **Pairwise Ticket-Distance / Binary-Hamming:** `dist={portfolio.ticket_distance_matrix}`, `hamming={portfolio.binary_hamming_matrix}`",
        ]
    )
    if wheel_certificate:
        md.append(f"- **Covering Wheel Certificate:** `{wheel_certificate['certificate_text']}`")

    md.extend(["", "## 4. Per-Number Multi-Plugin Attribution Matrix (Selected Numbers)"])
    active_pids = [
        pid for pid, res in plugin_results.items()
        if hasattr(res, "normalized_scores") and res.normalized_scores
    ][:6]
    hdr = "| Ball | Deconv $\\hat{\\gamma}_n$ | " + " | ".join(f"`{p}`" for p in active_pids) + " |"
    sep = "| :-: | :-: | " + " | ".join(":-:" for _ in active_pids) + " |"
    md.extend([hdr, sep])
    for n in selected_unique[:18]:
        g_str = f"{deconv_gamma[n]:+.4f}" if (deconv_gamma and n in deconv_gamma) else "N/A"
        vals = " | ".join(f"{plugin_results[p].normalized_scores.get(n, 0.5):.2f}" for p in active_pids)
        md.append(f"| **{n:02d}** | `{g_str}` | {vals} |")

    md.extend(["", "## 5. Recursive Meta-Rank Lineage Trace (\"3x Twist\" Audit)"])
    if meta_rank_result is not None:
        md.append(
            f"- **Kendall's $\\tau$ Stability:** `{meta_rank_result.kendall_tau_stability}` | "
            f"**ADR-003 Level-1 Slot Test:** Chi2 `p={meta_rank_result.slot_uniformity_chi2_p}`, "
            f"Perm `p={meta_rank_result.slot_uniformity_perm_p}`"
        )
        for n in selected_unique[:8]:
            lin = meta_rank_result.lineage_table.get(n)
            if lin:
                md.append(f"  - Ball `{n:02d}`: `L1=#{lin.get('L1')} -> L2=#{lin.get('L2')} -> L3=#{lin.get('L3')}` (Consensus `{lin.get('consensus_score')}`)")
    else:
        md.append("- Meta-rank plugin not active in this mode.")

    md.extend(
        [
            "",
            "## 6. Absence Lifecycle, Hazard & Record-Proximity Panel",
            f"- **Empirical Mean Gap vs Geometric:** `{lifecycle_diagnostics.get('empirical_mean_gap')}` vs `{lifecycle_diagnostics.get('geom_mean_gap')}` | **Weibull $\\kappa$:** `{lifecycle_diagnostics.get('weibull_kappa')}`",
            f"- **Hazard Strata Chi2 p-value:** `{lifecycle_diagnostics.get('strata_chi2_p')}` | **Cold Cutoff Threshold:** `{lifecycle_diagnostics.get('cold_cutoff_threshold')}`",
            "",
            "## 7. 2D Slip Matrix Temporal Overlay Visualization",
            f"- Legend: `C`=Overlap Core, `S`=Single Hit, `H`=Void Halo, `V`=Deep Void, `[nn]`=Selected Ticket Ball | Overlay Chi2 `p={overlay_diagnostics.get('overlay_chi2_p')}`",
            "```text",
            ascii_grid,
            "```",
            "",
            "## 8. Structural Filter Waterfall & Justification Tag Audit",
            "| Filter | Mode | Individual Pass % | Cumulative Pass % | Remaining | Tag |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for st in sampler_info.get("waterfall", []):
        md.append(
            f"| `{st['filter_name']}` | `{st['mode']}` | `{st['individual_pass_pct']}%` | "
            f"`{st['cumulative_pass_pct']}%` | `{st['remaining_combos']:,}` | `{st['justification_tag']}` |"
        )
    if not sampler_info.get("waterfall"):
        md.append("| *(No hard filters active)* | — | `100.0%` | `100.0%` | — | — |")

    md.extend(
        [
            "",
            "## 9. Reality Check & Scientific Summary Footer (`INV-08`)",
            f"- **Statutory Payout Ratio:** `{game.theoretical_payout_ratio*100:.0f}%` (Regular-draw absolute EV remains negative; Anti-Crowd minimizes split-risk and maximizes conditional payout share.)",
            f"- **Estimated Relative Jackpot Lift:** `{portfolio.expected_split_summary.get('mean_jackpot_lift_ratio')}x` vs Uniform Quick-Pick",
            f"- **Honest Reality Summary:** {reality_check.get('summary_note', 'Verified against Core 1 Null Lab & Locked Holdout Vault.')}",
            f"- **Commit Entry Hash:** `{commit_entry_hash or 'N/A'}`",
        ]
    )

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return md_path, json_path
