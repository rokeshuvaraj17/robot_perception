#!/usr/bin/env bash
# Record every episode of a manifest, one Isaac process per episode (skips complete ones; resumable).
# Usage: bash scripts/record_phase0.sh [manifest] [split: dev|test|all]
set -u
cd "$(dirname "$0")/.."
MAN=${1:-manifests/s1_phase0.json}
SPLIT=${2:-all}
mkdir -p logs/recording
IDS=$(scripts/venv_python.sh -c "
import json,sys; m=json.load(open('$MAN'))
eps=[e for e in m['episodes'] if '$SPLIT'=='all' or e['split']=='$SPLIT']
eps.sort(key=lambda e: (e['split']!='dev', e['episode_id']))
print(' '.join(e['episode_id'] for e in eps))")
for id in $IDS; do
  echo "[BATCH] $(date -Is) start $id"
  ~/isaacsim/python.sh sim/recording/record_episode.py --manifest "$MAN" --episode "$id" > "logs/recording/record_${id}.log" 2>&1
  echo "[BATCH] $(date -Is) exit=$? $(grep -h '\[RECORD\]' logs/recording/record_${id}.log | tail -1)"
done
echo "[BATCH] $(date -Is) done"
