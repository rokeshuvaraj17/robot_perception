#!/usr/bin/env bash
# Non-destructive system inventory for the SSOL pipeline.
# Usage: bash scripts/env_check/system_check.sh [ISAAC_SIM_DIR]
set -u
ISAAC_DIR="${1:-$HOME/isaacsim}"
section() { printf '\n== %s ==\n' "$1"; }

section "Date / host"
date -Iseconds; uname -srm
grep -E '^(PRETTY_NAME)=' /etc/os-release 2>/dev/null

section "CPU / RAM / disk"
lscpu | grep -E 'Model name|^CPU\(s\)'
free -h | head -2
df -h "$HOME" | tail -1

section "GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>&1
nvidia-smi | grep -o 'CUDA Version: [0-9.]*'

section "Isaac Sim"
if [ -f "$ISAAC_DIR/VERSION" ]; then
  echo "path: $ISAAC_DIR"; echo "version: $(cat "$ISAAC_DIR/VERSION")"
  echo "bundled python: $("$ISAAC_DIR/python.sh" --version 2>&1 | tail -1)"
else
  echo "MISSING: $ISAAC_DIR/VERSION"
fi
for e in isaacsim.sensors.experimental.rtx isaacsim.sensors.experimental.physics \
         isaacsim.robot.experimental.wheeled_robots isaacsim.ros2.bridge isaacsim.core.experimental.prims; do
  if [ -d "$ISAAC_DIR/exts/$e" ]; then echo "ext present: $e"; else echo "ext MISSING: $e"; fi
done
ls "$ISAAC_DIR/extscache" 2>/dev/null | grep -E '^isaacsim\.replicator\.agent\.core' | sed 's/^/extcache present: /'

section "System Python / analysis venv"
python3 --version
VENV="$(cd "$(dirname "$0")/../.." && pwd)/.venv"
if [ -x "$VENV/bin/python" ]; then echo "analysis venv: $VENV ($("$VENV/bin/python" --version))"; else echo "analysis venv MISSING: $VENV"; fi

section "ROS 2 / Nav2"
echo "ROS_DISTRO=${ROS_DISTRO:-<unset>}"
ls -d /opt/ros/* 2>/dev/null
for p in nav2_amcl nav2_map_server slam_toolbox; do
  if [ -d "/opt/ros/${ROS_DISTRO:-jazzy}/share/$p" ]; then echo "present: $p"; else echo "MISSING: $p"; fi
done

section "Git"
git --version
