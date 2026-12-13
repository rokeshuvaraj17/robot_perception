#!/usr/bin/env bash
# Run the isolated analysis venv without the system ROS 2 PYTHONPATH leaking in.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec env -u PYTHONPATH "$ROOT/.venv/bin/python" "$@"
