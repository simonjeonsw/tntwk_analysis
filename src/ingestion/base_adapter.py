"""Abstract BaseIngestionAdapter and shared raw snapshot utilities (Layer 1)."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.core.canonical_models import DrawRecord, PrizeTierRecord
from src.core.game_spec import GameSpec


DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,zh-TW;q=0.8,en-US;q=0.7,en;q=0.6",
}


def build_http_session(retries: int = 3, backoff_factor: float = 0.5) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(DEFAULT_HTTP_HEADERS)
    return session


def save_raw_snapshot(path: str | Path, content: bytes) -> str:
    """Save immutable raw snapshot bytes and return its SHA-256 hex digest."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


@dataclass
class IngestionBundle:
    game_id: str
    draws: list[DrawRecord]
    prize_tiers: list[PrizeTierRecord] = field(default_factory=list)
    audit_entries: list[dict[str, Any]] = field(default_factory=list)
    reconciliation_report: dict[str, Any] | None = None


class BaseIngestionAdapter(ABC):
    """Base contract for pluggable lottery data ingestion adapters (INV-05)."""

    source_name: str

    def __init__(self, raw_dir: str | Path = "data/raw") -> None:
        self.raw_dir = Path(raw_dir)
        self.session = build_http_session()

    @abstractmethod
    def ingest(self, game_spec: GameSpec) -> IngestionBundle:
        raise NotImplementedError
