"""Exports Registered Plugin Inventory & Updates docs/PROJECT_STATE.yaml (docs/08 §0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.core.registry import PluginRegistry


def collect_plugin_inventory() -> list[dict[str, Any]]:
    reg = PluginRegistry()
    reg.discover()
    items = []
    for spec in reg.list_specs():
        items.append(
            {
                "plugin_id": spec.plugin_id,
                "display_name": spec.display_name,
                "category": spec.category.value,
                "target_zone": spec.target_zone.value,
                "required_capabilities": list(spec.required_capabilities),
                "min_history_required": spec.min_history_required,
                "justification_tag": spec.justification_tag.value,
            }
        )
    return items


def sync_inventory_to_project_state(
    state_path: str | Path = "docs/PROJECT_STATE.yaml",
    inventory_json_path: str | Path = "data/reports/plugin_registry_inventory.json",
) -> dict[str, Any]:
    items = collect_plugin_inventory()
    inv_path = Path(inventory_json_path)
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    sp = Path(state_path)
    if sp.exists():
        state = yaml.safe_load(sp.read_text(encoding="utf-8"))
        state["registered_plugins_count"] = len(items)
        sp.write_text(yaml.safe_dump(state, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {"registered_plugins_count": len(items), "inventory_path": str(inv_path), "plugins": items}


if __name__ == "__main__":
    res = sync_inventory_to_project_state()
    print(f"[registry_inventory] Registered {res['registered_plugins_count']} plugins -> {res['inventory_path']}")
    for p in res["plugins"]:
        print(f"  - {p['plugin_id']:32s} [{p['category']:17s}] caps={p['required_capabilities']}")
