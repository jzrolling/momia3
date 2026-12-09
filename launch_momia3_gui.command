#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export QT_MAC_WANTS_LAYER=1
# Clear possibly-corrupt window/multi-monitor geometry that triggers
# degenerate GL viewports on macOS + PyQt6 (napari #6550 class of bugs).
.venv/bin/napari --reset >/dev/null 2>&1 || true
if [ "${1:-}" = "--sp003" ]; then
  exec .venv/bin/momia3 gui examples/data/sp003_workspace
elif [ -n "${1:-}" ]; then
  exec .venv/bin/momia3 gui "$1"
else
  exec .venv/bin/momia3 gui
fi
