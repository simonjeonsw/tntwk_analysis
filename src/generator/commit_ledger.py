"""Tamper-Evident Hash-Chained SHA-256 Pre-Draw Commit-Reveal Ledger (docs/07 §3)."""

from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.core.canonical_models import DrawRecord, PrizeTierRecord, Ticket
from src.core.game_spec import GameSpec
from src.truth_core.null_lab.scoring_rules import information_bit_gain


def canonical_json_bytes(obj: Any) -> bytes:
    """Exact canonical serialization per docs/07 §3."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


class CommitRevealLedger:
    """Append-only, hash-chained SHA-256 ledger eliminating hindsight bias forever."""

    def __init__(self, ledger_path: str | Path = "data/ledger/commit_ledger.jsonl") -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def read_entries(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        entries = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries

    def last_hash(self) -> str:
        entries = self.read_entries()
        return str(entries[-1]["entry_hash"]) if entries else "GENESIS"

    def append_commit(
        self,
        game_id: str,
        target_official_draw_id: str,
        mode_id: str,
        tickets: list[Ticket],
        draw_cutoff_utc: datetime,
        master_random_seed: int,
        experiment_config_sha256: str,
        data_snapshot_sha256: str = "LOCAL_SNAPSHOT",
        git_commit_sha: str = "HEAD",
        predicted_prob_vector: dict[int, float] | None = None,
        privacy_mode: Literal["PLAINTEXT", "SALTED_HASH"] = "PLAINTEXT",
        commit_timestamp_utc: datetime | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        """Append a pre-draw COMMIT entry chained to prev_entry_hash.

        Returns: (entry_dict, plaintext_salt_if_blind_commit_else_None)
        """
        now_utc = commit_timestamp_utc or datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        if draw_cutoff_utc.tzinfo is None:
            draw_cutoff_utc = draw_cutoff_utc.replace(tzinfo=timezone.utc)

        is_pre_draw = now_utc < draw_cutoff_utc
        tickets_payload = [t.model_dump() for t in tickets]

        salt: str | None = None
        salt_hash: str | None = None
        if privacy_mode == "SALTED_HASH":
            salt = secrets.token_hex(16)
            salt_hash = hashlib.sha256(salt.encode("utf-8")).hexdigest()
            pred_sha = hashlib.sha256(
                salt.encode("utf-8") + canonical_json_bytes(tickets_payload)
            ).hexdigest()
            stored_tickets = None
        else:
            pred_sha = sha256_canonical(tickets_payload)
            stored_tickets = tickets_payload

        prob_sha = sha256_canonical(predicted_prob_vector) if predicted_prob_vector else None
        existing = self.read_entries()
        entry_id = f"{now_utc.strftime('%Y%m%d')}_{game_id}_{mode_id.lower()}_{len(existing)+1:03d}"

        entry: dict[str, Any] = {
            "ledger_version": "1.1",
            "entry_id": entry_id,
            "entry_type": "COMMIT",
            "prev_entry_hash": self.last_hash(),
            "commit_timestamp_utc": now_utc.isoformat().replace("+00:00", "Z"),
            "draw_cutoff_utc": draw_cutoff_utc.isoformat().replace("+00:00", "Z"),
            "is_strictly_pre_draw": bool(is_pre_draw),
            "game_id": game_id,
            "target_official_draw_id": str(target_official_draw_id),
            "mode_id": mode_id,
            "git_commit_sha": git_commit_sha,
            "experiment_config_sha256": experiment_config_sha256,
            "data_snapshot_sha256": data_snapshot_sha256,
            "master_random_seed": int(master_random_seed),
            "privacy_mode": privacy_mode,
            "payload_salt_sha256": salt_hash,
            "prediction_payload_sha256": pred_sha,
            "predicted_prob_vector_sha256": prob_sha,
            "tickets": stored_tickets,
        }
        entry["entry_hash"] = sha256_canonical(entry)

        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry, salt

    def verify_ledger(self) -> dict[str, Any]:
        """Re-hash every entry from GENESIS to tip and verify strictly pre-draw timestamps."""
        entries = self.read_entries()
        expected_prev = "GENESIS"
        errors: list[str] = []

        for idx, entry in enumerate(entries):
            if entry.get("prev_entry_hash") != expected_prev:
                errors.append(
                    f"Entry #{idx} ({entry.get('entry_id')}): prev_entry_hash mismatch "
                    f"(expected {expected_prev[:12]}..., got {str(entry.get('prev_entry_hash'))[:12]}...)"
                )
            claimed_hash = entry.get("entry_hash")
            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            recomputed = sha256_canonical(body)
            if claimed_hash != recomputed:
                errors.append(
                    f"Entry #{idx} ({entry.get('entry_id')}): entry_hash TAMPERED "
                    f"(claimed {str(claimed_hash)[:12]}... != recomputed {recomputed[:12]}...)"
                )
            if entry.get("entry_type") == "COMMIT":
                ts = datetime.fromisoformat(entry["commit_timestamp_utc"].replace("Z", "+00:00"))
                co = datetime.fromisoformat(entry["draw_cutoff_utc"].replace("Z", "+00:00"))
                if not (ts < co) or not entry.get("is_strictly_pre_draw"):
                    errors.append(
                        f"Entry #{idx} ({entry.get('entry_id')}): NOT strictly pre-draw ({ts} >= {co})"
                    )
                if entry.get("privacy_mode") == "PLAINTEXT" and entry.get("tickets") is not None:
                    if sha256_canonical(entry["tickets"]) != entry.get("prediction_payload_sha256"):
                        errors.append(f"Entry #{idx}: tickets payload hash mismatch!")
            expected_prev = str(claimed_hash)

        return {
            "valid": len(errors) == 0,
            "entry_count": len(entries),
            "tip_hash": expected_prev,
            "errors": errors,
        }

    def reveal_and_score_commit(
        self,
        commit_entry_id: str,
        actual_draw: DrawRecord,
        game: GameSpec,
        prize_tiers: list[PrizeTierRecord] | None = None,
        predicted_prob_vector: dict[int, float] | None = None,
        blind_tickets: list[dict[str, Any]] | None = None,
        blind_salt: str | None = None,
    ) -> dict[str, Any]:
        """Score a verified pre-draw COMMIT against actual draw & append REVEAL_SCORE entry."""
        vcheck = self.verify_ledger()
        if not vcheck["valid"]:
            raise ValueError(f"Refusing to reveal on invalid ledger: {vcheck['errors']}")

        entries = self.read_entries()
        commit = next(
            (e for e in entries if e.get("entry_id") == commit_entry_id and e.get("entry_type") == "COMMIT"),
            None,
        )
        if commit is None:
            raise KeyError(f"COMMIT entry_id '{commit_entry_id}' not found.")

        if commit["privacy_mode"] == "SALTED_HASH":
            if blind_tickets is None or blind_salt is None:
                raise ValueError("SALTED_HASH reveal requires blind_tickets and blind_salt.")
            check_sha = hashlib.sha256(
                blind_salt.encode("utf-8") + canonical_json_bytes(blind_tickets)
            ).hexdigest()
            if check_sha != commit["prediction_payload_sha256"]:
                raise ValueError("Blind commit salt/tickets hash verification FAILED!")
            tickets = blind_tickets
        else:
            tickets = commit["tickets"]

        actual_main = set(actual_draw.main_nums_sorted)
        actual_sec = actual_draw.secondary_num
        tier_by_code = {pt.match_rule_code: pt for pt in (prize_tiers or [])}
        spec_tier_by_code = {t.match_rule_code: t for t in game.prize_tiers}

        ticket_results = []
        total_payout = 0.0
        for tk in tickets:
            main_hits = len(set(tk["main"]) & actual_main)
            sec_hit = 1 if (actual_sec is not None and (
                (game.pools.secondary.mode == "independent_pool" and tk.get("secondary") == actual_sec)
                or (game.pools.secondary.mode == "same_pool_bonus" and actual_sec in set(tk["main"]))
            )) else 0
            code = (
                f"Z1:{main_hits}+Z2:{sec_hit}"
                if game.pools.secondary.mode == "independent_pool"
                else f"{main_hits}+{sec_hit}"
            )
            # Match prize tier (handling KR 4+1/3+1 collapsing to 4+0/3+0 when no bonus tier exists)
            pt = tier_by_code.get(code)
            sp_t = spec_tier_by_code.get(code)
            if sp_t is None and game.pools.secondary.mode == "same_pool_bonus" and sec_hit == 1:
                fallback_code = f"{main_hits}+0"
                pt = tier_by_code.get(fallback_code)
                sp_t = spec_tier_by_code.get(fallback_code)

            payout = 0.0
            tier_label = "NO_PRIZE"
            if sp_t is not None:
                tier_label = sp_t.tier_label
                if sp_t.is_fixed_prize and sp_t.fixed_prize_local is not None:
                    # Strictly protect fixed-prize tiers from +1 winner dilution!
                    payout = float(sp_t.fixed_prize_local)
                elif pt is not None:
                    if pt.is_fixed_prize and pt.prize_per_winner_local is not None:
                        payout = float(pt.prize_per_winner_local)
                    elif pt.total_tier_payout_local is not None and pt.winner_count is not None:
                        # Pari-mutuel +1 winner dilution
                        payout = float(pt.total_tier_payout_local) / float(pt.winner_count + 1)
                    elif pt.prize_per_winner_local is not None:
                        payout = float(pt.prize_per_winner_local)

            total_payout += payout
            ticket_results.append(
                {
                    "ticket_idx": tk["ticket_idx"],
                    "main_hits": main_hits,
                    "sec_hit": sec_hit,
                    "tier_label": tier_label,
                    "payout_local": round(payout, 2),
                }
            )

        delta_bits = None
        if predicted_prob_vector:
            min_m, max_m, pick_m = game.pool_bounds("main")
            n_pool = max_m - min_m + 1
            p_row = np.array([[predicted_prob_vector[min_m + i] for i in range(n_pool)]], dtype=np.float64)
            y_row = np.zeros((1, n_pool), dtype=np.uint8)
            for num in actual_draw.main_nums_sorted:
                y_row[0, num - min_m] = 1
            delta_bits = round(float(information_bit_gain(p_row, y_row, n_pool, pick_m)[0]), 6)

        reveal_entry: dict[str, Any] = {
            "ledger_version": "1.1",
            "entry_id": f"REVEAL_{commit_entry_id}",
            "entry_type": "REVEAL_SCORE",
            "prev_entry_hash": self.last_hash(),
            "reveal_timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "commit_entry_id": commit_entry_id,
            "game_id": game.game_id,
            "actual_official_draw_id": actual_draw.official_draw_id,
            "actual_main": list(actual_draw.main_nums_sorted),
            "actual_secondary": actual_draw.secondary_num,
            "ticket_results": ticket_results,
            "total_payout_local": round(total_payout, 2),
            "log_loss_delta_bits": delta_bits,
        }
        reveal_entry["entry_hash"] = sha256_canonical(reveal_entry)

        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(reveal_entry, ensure_ascii=False) + "\n")
        return reveal_entry
