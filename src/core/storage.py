"""Canonical DuckDB + Parquet storage manager (docs/02 §3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from src.core.canonical_models import DrawRecord, PrizeTierRecord


CANONICAL_DDL = """
CREATE TABLE IF NOT EXISTS draws (
    game_id VARCHAR NOT NULL,
    draw_seq INTEGER NOT NULL,
    official_draw_id VARCHAR NOT NULL,
    draw_date DATE NOT NULL,
    era_regime VARCHAR,
    main_nums_sorted VARCHAR NOT NULL,
    main_nums_draw_order VARCHAR,
    secondary_num UTINYINT,
    is_special_event BOOLEAN NOT NULL DEFAULT FALSE,
    total_sales_local DOUBLE,
    ticket_unit_price DOUBLE,
    ticket_count_est DOUBLE,
    rollover_count INTEGER,
    jackpot_pool_local DOUBLE,
    auto_winners_t1 INTEGER,
    semi_auto_winners_t1 INTEGER,
    manual_winners_t1 INTEGER,
    machine_id VARCHAR,
    ball_set_id VARCHAR,
    source_tier VARCHAR,
    ingested_at TIMESTAMP,
    PRIMARY KEY (game_id, draw_seq)
);

CREATE TABLE IF NOT EXISTS draw_numbers (
    game_id VARCHAR NOT NULL,
    draw_seq INTEGER NOT NULL,
    zone_type VARCHAR NOT NULL,
    number UTINYINT NOT NULL,
    draw_position UTINYINT,
    sorted_rank UTINYINT NOT NULL,
    PRIMARY KEY (game_id, draw_seq, zone_type, number)
);

CREATE TABLE IF NOT EXISTS draw_prize_tiers (
    game_id VARCHAR NOT NULL,
    draw_seq INTEGER NOT NULL,
    tier_rank UTINYINT NOT NULL,
    tier_label VARCHAR,
    match_rule_code VARCHAR,
    winner_count BIGINT,
    prize_per_winner_local DOUBLE,
    total_tier_payout_local DOUBLE,
    is_fixed_prize BOOLEAN,
    PRIMARY KEY (game_id, draw_seq, tier_rank)
);

CREATE TABLE IF NOT EXISTS ingestion_audit (
    audit_id VARCHAR PRIMARY KEY,
    game_id VARCHAR NOT NULL,
    source_name VARCHAR NOT NULL,
    source_url VARCHAR,
    http_status INTEGER,
    overlap_draw_count INTEGER,
    overlap_mismatch_count INTEGER,
    raw_snapshot_sha256 VARCHAR,
    notes VARCHAR,
    logged_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS draw_rehearsals (
    game_id VARCHAR NOT NULL,
    draw_seq INTEGER NOT NULL,
    official_draw_id VARCHAR NOT NULL,
    rehearsal_nums VARCHAR NOT NULL,
    source_name VARCHAR,
    PRIMARY KEY (game_id, draw_seq)
);

CREATE TABLE IF NOT EXISTS verified_facts_log (
    probe_run_id VARCHAR PRIMARY KEY,
    verified_facts_path VARCHAR NOT NULL,
    file_sha256 VARCHAR NOT NULL,
    summary_json VARCHAR,
    logged_at TIMESTAMP
);
"""


class StorageManager:
    """Unified DuckDB and Parquet I/O manager for LOTTO-ANALYTICS-OS."""

    def __init__(
        self,
        db_path: str | Path = "data/processed/lottery_master.db",
        data_root: str | Path = "data",
    ) -> None:
        self.db_path = Path(db_path)
        self.data_root = Path(data_root)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self.connect() as con:
            con.execute(CANONICAL_DDL)

    def upsert_draws(self, records: list[DrawRecord]) -> int:
        if not records:
            return 0
        draw_rows = []
        num_rows = []
        for r in records:
            draw_rows.append(
                (
                    r.game_id,
                    r.draw_seq,
                    r.official_draw_id,
                    r.draw_date,
                    r.era_regime,
                    json.dumps(list(r.main_nums_sorted)),
                    json.dumps(list(r.main_nums_draw_order))
                    if r.main_nums_draw_order is not None
                    else None,
                    r.secondary_num,
                    r.is_special_event,
                    r.total_sales_local,
                    r.ticket_unit_price,
                    r.ticket_count_est,
                    r.rollover_count,
                    r.jackpot_pool_local,
                    r.auto_winners_t1,
                    r.semi_auto_winners_t1,
                    r.manual_winners_t1,
                    r.machine_id,
                    r.ball_set_id,
                    r.source_tier,
                    r.ingested_at.replace(tzinfo=None),
                )
            )
            order_pos = (
                {n: idx + 1 for idx, n in enumerate(r.main_nums_draw_order)}
                if r.main_nums_draw_order is not None
                else {}
            )
            for rank_idx, n in enumerate(r.main_nums_sorted, start=1):
                num_rows.append(
                    (r.game_id, r.draw_seq, "main", n, order_pos.get(n), rank_idx)
                )
            if r.secondary_num is not None:
                num_rows.append(
                    (r.game_id, r.draw_seq, "secondary", r.secondary_num, None, 1)
                )

        draw_tbl = pa.table(
            {
                "game_id": [r[0] for r in draw_rows],
                "draw_seq": pa.array([r[1] for r in draw_rows], type=pa.int32()),
                "official_draw_id": [r[2] for r in draw_rows],
                "draw_date": [r[3] for r in draw_rows],
                "era_regime": [r[4] for r in draw_rows],
                "main_nums_sorted": [r[5] for r in draw_rows],
                "main_nums_draw_order": pa.array([r[6] for r in draw_rows], type=pa.string()),
                "secondary_num": pa.array([r[7] for r in draw_rows], type=pa.uint8()),
                "is_special_event": pa.array([r[8] for r in draw_rows], type=pa.bool_()),
                "total_sales_local": pa.array([r[9] for r in draw_rows], type=pa.float64()),
                "ticket_unit_price": pa.array([r[10] for r in draw_rows], type=pa.float64()),
                "ticket_count_est": pa.array([r[11] for r in draw_rows], type=pa.float64()),
                "rollover_count": pa.array([r[12] for r in draw_rows], type=pa.int32()),
                "jackpot_pool_local": pa.array([r[13] for r in draw_rows], type=pa.float64()),
                "auto_winners_t1": pa.array([r[14] for r in draw_rows], type=pa.int32()),
                "semi_auto_winners_t1": pa.array([r[15] for r in draw_rows], type=pa.int32()),
                "manual_winners_t1": pa.array([r[16] for r in draw_rows], type=pa.int32()),
                "machine_id": pa.array([r[17] for r in draw_rows], type=pa.string()),
                "ball_set_id": pa.array([r[18] for r in draw_rows], type=pa.string()),
                "source_tier": [r[19] for r in draw_rows],
                "ingested_at": [r[20] for r in draw_rows],
            }
        )
        num_tbl = pa.table(
            {
                "game_id": [r[0] for r in num_rows],
                "draw_seq": pa.array([r[1] for r in num_rows], type=pa.int32()),
                "zone_type": [r[2] for r in num_rows],
                "number": pa.array([r[3] for r in num_rows], type=pa.uint8()),
                "draw_position": pa.array([r[4] for r in num_rows], type=pa.uint8()),
                "sorted_rank": pa.array([r[5] for r in num_rows], type=pa.uint8()),
            }
        )

        rehearsal_rows = []
        for r in records:
            if r.rehearsal_nums is not None:
                rehearsal_rows.append(
                    (
                        r.game_id,
                        r.draw_seq,
                        r.official_draw_id,
                        json.dumps(list(r.rehearsal_nums)),
                        "KR_LOTTOPLAY_REHEARSAL",
                    )
                )

        with self.connect() as con:
            con.register("_tmp_draws", draw_tbl)
            con.execute("INSERT OR REPLACE INTO draws SELECT * FROM _tmp_draws")
            con.register("_tmp_nums", num_tbl)
            con.execute("INSERT OR REPLACE INTO draw_numbers SELECT * FROM _tmp_nums")
            if rehearsal_rows:
                reh_tbl = pa.table(
                    {
                        "game_id": [x[0] for x in rehearsal_rows],
                        "draw_seq": pa.array([x[1] for x in rehearsal_rows], type=pa.int32()),
                        "official_draw_id": [x[2] for x in rehearsal_rows],
                        "rehearsal_nums": [x[3] for x in rehearsal_rows],
                        "source_name": [x[4] for x in rehearsal_rows],
                    }
                )
                con.register("_tmp_reh", reh_tbl)
                con.execute("INSERT OR REPLACE INTO draw_rehearsals SELECT * FROM _tmp_reh")
        return len(records)

    def load_rehearsals(self, game_id: str) -> dict[int, tuple[int, ...]]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT draw_seq, rehearsal_nums FROM draw_rehearsals WHERE game_id = ? ORDER BY draw_seq ASC",
                [game_id],
            ).fetchall()
        return {int(seq): tuple(json.loads(nums)) for seq, nums in rows}

    def upsert_prize_tiers(self, records: list[PrizeTierRecord]) -> int:
        if not records:
            return 0
        tier_tbl = pa.table(
            {
                "game_id": [r.game_id for r in records],
                "draw_seq": pa.array([r.draw_seq for r in records], type=pa.int32()),
                "tier_rank": pa.array([r.tier_rank for r in records], type=pa.uint8()),
                "tier_label": [r.tier_label for r in records],
                "match_rule_code": [r.match_rule_code for r in records],
                "winner_count": pa.array([r.winner_count for r in records], type=pa.int64()),
                "prize_per_winner_local": pa.array(
                    [r.prize_per_winner_local for r in records], type=pa.float64()
                ),
                "total_tier_payout_local": pa.array(
                    [r.total_tier_payout_local for r in records], type=pa.float64()
                ),
                "is_fixed_prize": pa.array([r.is_fixed_prize for r in records], type=pa.bool_()),
            }
        )
        with self.connect() as con:
            con.register("_tmp_tiers", tier_tbl)
            con.execute("INSERT OR REPLACE INTO draw_prize_tiers SELECT * FROM _tmp_tiers")
        return len(records)

    def load_draws(
        self,
        game_id: str,
        include_special_events: bool = False,
        max_draw_seq: Optional[int] = None,
    ) -> list[DrawRecord]:
        clauses = ["game_id = ?"]
        params: list[Any] = [game_id]
        if not include_special_events:
            clauses.append("is_special_event = FALSE")
        if max_draw_seq is not None:
            clauses.append("draw_seq <= ?")
            params.append(int(max_draw_seq))
        sql = f"""
            SELECT game_id, draw_seq, official_draw_id, draw_date, era_regime,
                   main_nums_sorted, main_nums_draw_order, secondary_num, is_special_event,
                   total_sales_local, ticket_unit_price, ticket_count_est, rollover_count,
                   jackpot_pool_local, auto_winners_t1, semi_auto_winners_t1, manual_winners_t1,
                   machine_id, ball_set_id, source_tier, ingested_at
            FROM draws
            WHERE {' AND '.join(clauses)}
            ORDER BY draw_seq ASC
        """
        with self.connect() as con:
            rows = con.execute(sql, params).fetchall()

        out: list[DrawRecord] = []
        for row in rows:
            out.append(
                DrawRecord(
                    game_id=row[0],
                    draw_seq=row[1],
                    official_draw_id=row[2],
                    draw_date=row[3],
                    era_regime=row[4] or "UNKNOWN",
                    main_nums_sorted=tuple(json.loads(row[5])),
                    main_nums_draw_order=tuple(json.loads(row[6])) if row[6] else None,
                    secondary_num=row[7],
                    is_special_event=bool(row[8]),
                    total_sales_local=row[9],
                    ticket_unit_price=row[10],
                    ticket_count_est=row[11],
                    rollover_count=row[12],
                    jackpot_pool_local=row[13],
                    auto_winners_t1=row[14],
                    semi_auto_winners_t1=row[15],
                    manual_winners_t1=row[16],
                    machine_id=row[17],
                    ball_set_id=row[18],
                    source_tier=row[19] or "UNKNOWN",
                    ingested_at=(
                        row[20].replace(tzinfo=timezone.utc)
                        if isinstance(row[20], datetime)
                        else datetime.now(timezone.utc)
                    ),
                )
            )
        return out

    def load_prize_tiers(
        self, game_id: str, max_draw_seq: Optional[int] = None
    ) -> list[PrizeTierRecord]:
        clauses = ["game_id = ?"]
        params: list[Any] = [game_id]
        if max_draw_seq is not None:
            clauses.append("draw_seq <= ?")
            params.append(int(max_draw_seq))
        sql = f"""
            SELECT game_id, draw_seq, tier_rank, tier_label, match_rule_code,
                   winner_count, prize_per_winner_local, total_tier_payout_local, is_fixed_prize
            FROM draw_prize_tiers
            WHERE {' AND '.join(clauses)}
            ORDER BY draw_seq ASC, tier_rank ASC
        """
        with self.connect() as con:
            rows = con.execute(sql, params).fetchall()
        return [
            PrizeTierRecord(
                game_id=r[0],
                draw_seq=r[1],
                tier_rank=r[2],
                tier_label=r[3] or "",
                match_rule_code=r[4] or "",
                winner_count=r[5],
                prize_per_winner_local=r[6],
                total_tier_payout_local=r[7],
                is_fixed_prize=bool(r[8]),
            )
            for r in rows
        ]

    def log_ingestion_audit(
        self,
        audit_id: str,
        game_id: str,
        source_name: str,
        source_url: Optional[str] = None,
        http_status: Optional[int] = None,
        overlap_draw_count: Optional[int] = None,
        overlap_mismatch_count: Optional[int] = None,
        raw_snapshot_sha256: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> None:
        with self.connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO ingestion_audit VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    audit_id,
                    game_id,
                    source_name,
                    source_url,
                    http_status,
                    overlap_draw_count,
                    overlap_mismatch_count,
                    raw_snapshot_sha256,
                    notes,
                    datetime.now(timezone.utc).replace(tzinfo=None),
                ),
            )

    @staticmethod
    def write_parquet(table: pa.Table, path: str | Path, compression: str = "zstd") -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out, compression=compression)
        return out

    @staticmethod
    def read_parquet_batches(
        path: str | Path, batch_size: int = 500_000, columns: Optional[list[str]] = None
    ) -> Iterator[pa.RecordBatch]:
        pf = pq.ParquetFile(path)
        yield from pf.iter_batches(batch_size=batch_size, columns=columns)
