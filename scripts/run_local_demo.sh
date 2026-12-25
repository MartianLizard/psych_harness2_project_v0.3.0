#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
OUT="${1:-runs/local-smoke-$(date +%Y%m%d-%H%M%S)-$$}"
python -m psychbench.cli generate --seed 41 --people 5 --texts-per-person 3 --out "$OUT"
python -m psychbench.cli validate "$OUT"
python scripts/verify_repo.py
pytest -q
printf '\nSmoke-test run published at %s\n' "$OUT"
printf 'Only %s/candidate/tasks/<one-task>.json should be mounted into a candidate container.\n' "$OUT"
printf 'Never mount %s/private/ or %s/oracle/.\n' "$OUT" "$OUT"
