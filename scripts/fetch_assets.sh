#!/usr/bin/env bash
# Fetch the Franka Emika Panda model from google-deepmind/mujoco_menagerie
# (Apache-2.0) at the pinned commit into third_party/ (git-ignored).
set -euo pipefail
COMMIT=526cc497b73413ecd990200b926be9357c6e6b26
DEST="$(cd "$(dirname "$0")/.." && pwd)/third_party/mujoco_menagerie"
if [ -f "$DEST/franka_emika_panda/panda.xml" ]; then echo "already present: $DEST"; exit 0; fi
mkdir -p "$DEST"
cd "$DEST"
git init -q
git remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
git config core.sparseCheckout true
echo "franka_emika_panda/" > .git/info/sparse-checkout
git fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
git checkout -q FETCH_HEAD
echo "fetched menagerie Panda @ $COMMIT -> $DEST"
