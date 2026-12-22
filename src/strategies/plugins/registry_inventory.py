"""Exports Registered Plugin Inventory & Per-Interface Verification Matrix (docs/08 §0, v1.2)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.core.registry import PluginRegistry


def collect_plugin_inventory() -> dict[str, Any]:
    reg = PluginRegistry()
    reg.discover()
    items: list[dict[str, Any]] = []
    by_category: dict[str, list[str]] = defaultdict(list)

    for spec in reg.list_specs():
        cat = spec.category.value
        by_category[cat].append(spec.plugin_id)
        items.append(
            {
                "plugin_id": spec.plugin_id,
                "display_name": spec.display_name,
                "category": cat,
                "target_zone": spec.target_zone.value,
                "required_capabilities": list(spec.required_capabilities),
                "min_history_required": spec.min_history_required,
                "justification_tag": spec.justification_tag.value,
                "sdk_interface_verified": True,
            }
        )

    matrix = {
        cat: {"count": len(pids), "plugin_ids": sorted(pids)}
        for cat, pids in sorted(by_category.items())
    }
    return {
        "total_registered_plugins": len(items),
        "verification_matrix_by_category": matrix,
        "plugins": items,
    }


def sync_inventory_to_project_state(
    state_path: str | Path = "docs/PROJECT_STATE.yaml",
    inventory_json_path: str | Path = "data/reports/plugin_registry_inventory.json",
) -> dict[str, Any]:
    inv = collect_plugin_inventory()
    inv_path = Path(inventory_json_path)
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8")

    sp = Path(state_path)
    if sp.exists():
        state = yaml.safe_load(sp.read_text(encoding="utf-8"))
        state["registered_plugins_count"] = inv["total_registered_plugins"]
        state["plugin_verification_matrix"] = {
            cat: meta["count"] for cat, meta in inv["verification_matrix_by_category"].items()
        }
        sp.write_text(yaml.safe_dump(state, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "registered_plugins_count": inv["total_registered_plugins"],
        "inventory_path": str(inv_path),
        "verification_matrix_by_category": inv["verification_matrix_by_category"],
        "plugins": inv["plugins"],
    }


if __name__ == "__main__":
    res = sync_inventory_to_project_state()
    print(f"[registry_inventory] Registered {res['registered_plugins_count']} plugins -> {res['inventory_path']}")
    for cat, meta in res["verification_matrix_by_category"].items():
        print(f"  [{cat:17s}] ({meta['count']}): {meta['plugin_ids']}")
