#!/usr/bin/env bash
# One-time setup: the course repository at the commit the results were made with, its hand assets, and the Python environment.
#   bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=9540172640099ac764e3eeca52d09265dbb018fb
if [[ ! -d third_party/cis6280/.git ]]; then
  git clone https://github.com/GMLR-Penn/cis6280-final-project.git third_party/cis6280
fi
git -C third_party/cis6280 checkout --quiet "$COMMIT"
uv sync
uv run python third_party/cis6280/scripts/fetch_assets.py
MUJOCO_GL=${MUJOCO_GL:-egl} uv run python -c 'from stack.agent import Robot; Robot(); print("Environment ready.")'
