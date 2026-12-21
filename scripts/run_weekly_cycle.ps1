# Stage 5 Weekly Incremental Operations Script (Windows PowerShell)
# Usage: .\scripts\run_weekly_cycle.ps1
# Runs: Incremental 3-game ingest -> QA G1-G8 -> MODE_D Watchdog -> Reveal past commits -> New MODE_C commit & 9-section reports
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
.\.venv\Scripts\python.exe -u -m src.modes.cli weekly-cycle --preset configs/experiments/preset_hybrid_balanced.yaml --commit
