#!/usr/bin/env bash
# Prepare the RoboTwin 2.0 simulator tree used by the Z-sight evaluation.
#
#   scripts/robotwin/setup_robotwin.sh <ROOT>        # creates <ROOT>/RoboTwin
#
# 1. official RoboTwin at tag `release` (commit bf44be51), unmodified, 2. CuRobo v0.7.8 inside envs/,
# 3. official assets.
set -euo pipefail
ROOT=${1:?usage: setup_robotwin.sh <ROOT>}
ROBOTWIN_COMMIT=bf44be51cf5717a5595ce59447f2cf5263d2aa95
CUROBO_COMMIT=d64c4b005459db10c5dd867d8b30a87d5bda9bdb       # v0.7.8
ASSETS_REVISION=981c92aa34d8f94d4cff47e0d5bc2f7d4e0af042
# objects.zip as it was for the paper evaluation; later revisions drop one clutter object, which changes the
# randomized scenes.
OBJECTS_REVISION=d84c2ed51c0185268845160907d3ec70348b2ffb
PY=${ROBOTWIN_PYTHON:-/opt/venv-robotwin/bin/python}
mkdir -p "$ROOT"; cd "$ROOT"

if [ ! -d RoboTwin/.git ]; then
  git clone https://github.com/RoboTwin-Platform/RoboTwin.git RoboTwin
  git -C RoboTwin checkout -q "$ROBOTWIN_COMMIT"
fi
if [ ! -d RoboTwin/envs/curobo/.git ]; then
  git clone https://github.com/NVlabs/curobo.git RoboTwin/envs/curobo
  git -C RoboTwin/envs/curobo checkout -q "$CUROBO_COMMIT"
fi
if [ ! -d RoboTwin/assets/objects ]; then
  hf download TianxingChen/RoboTwin2.0 embodiments.zip background_texture.zip \
      --repo-type dataset --revision "$ASSETS_REVISION" --local-dir RoboTwin/assets
  hf download TianxingChen/RoboTwin2.0 objects.zip \
      --repo-type dataset --revision "$OBJECTS_REVISION" --local-dir RoboTwin/assets
  (cd RoboTwin/assets && for z in embodiments objects background_texture; do unzip -q "$z.zip" && rm "$z.zip"; done)
  (cd RoboTwin && "$PY" script/update_embodiment_config_path.py)
fi
echo "RoboTwin tree ready under $ROOT"
