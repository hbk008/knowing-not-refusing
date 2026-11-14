#!/usr/bin/env bash
# Run once on every NEW RunPod pod:  bash /workspace/knowing-not-refusing/scripts/pod_bootstrap.sh
# Idea: the pod's own disk is disposable; everything that matters lives on /workspace (network volume).
# This script re-creates the disposable parts (tools, env vars) in ~1-2 minutes.
set -euo pipefail

REPO=/workspace/knowing-not-refusing

# 1. Caches on the volume so downloads survive pod restarts
mkdir -p /workspace/hf_cache /workspace/.uv_cache
grep -q "HF_HOME=/workspace/hf_cache" ~/.bashrc || cat >> ~/.bashrc <<'EOF'
export HF_HOME=/workspace/hf_cache
export UV_CACHE_DIR=/workspace/.uv_cache
export UV_LINK_MODE=copy          # cache and venv may sit on different filesystems
export PATH="$HOME/.local/bin:$PATH"
export LIBERO_CONFIG_PATH=/workspace/.libero   # LIBERO config on the volume (EXP-001)
export MUJOCO_GL=egl                           # headless MuJoCo rendering
cd /workspace/knowing-not-refusing 2>/dev/null || true
EOF
export HF_HOME=/workspace/hf_cache UV_CACHE_DIR=/workspace/.uv_cache UV_LINK_MODE=copy PATH="$HOME/.local/bin:$PATH"

# 2. Basic tools
apt-get update -qq && apt-get install -y -qq tmux git curl htop nvtop >/dev/null || true
# EGL dispatcher for headless MuJoCo rendering (LIBERO, MUJOCO_GL=egl); added for EXP-001
apt-get install -y libegl1 libgles2 >/dev/null || true

# 3. uv (Python env manager) and Claude Code (both install into ~/.local/bin)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v claude >/dev/null || curl -fsSL https://claude.ai/install.sh | bash

# 4. Git uses the deploy key stored on the volume (key path is saved in the repo's own .git/config)
if [ -d "$REPO/.git" ]; then
  chmod 600 /workspace/.ssh/knr_deploy
  git -C "$REPO" config core.sshCommand "ssh -i /workspace/.ssh/knr_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
  git -C "$REPO" pull --ff-only || echo "pull failed: check the deploy key"
fi

# 4b. LIBERO assets: pinned copy on the volume, linked where hf-libero looks (get_assets_path)
LIBERO_ASSETS=/workspace/libero_assets/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6   # lerobot/libero-assets@0b3ea86
[ -d "$LIBERO_ASSETS" ] && mkdir -p ~/.cache/libero && ln -sfn "$LIBERO_ASSETS" ~/.cache/libero/assets || echo "LIBERO assets missing on volume"
[ -f /workspace/.libero/config.yaml ] || echo "LIBERO config missing: run 'echo N | LIBERO_CONFIG_PATH=/workspace/.libero uv run python -c \"import libero.libero\"'"

# 5. Python env from the lock file (after EXP-000 creates it)
[ -f "$REPO/uv.lock" ] && (cd "$REPO" && uv sync) || echo "no uv.lock yet (fine before EXP-000)"

nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /workspace | tail -1
echo "Bootstrap done. Next: 'source ~/.bashrc', 'tmux new -s main', then 'claude' (log in on first run)."
