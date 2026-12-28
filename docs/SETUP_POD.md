# Pod setup (RunPod) — reference

Mental model: **the volume is the hard drive, the pod is a rented computer you plug into it.**
The pod's own disk (incl. ~/) is wiped when it is terminated; /workspace (network volume) is not.
So: repo, HF cache, uv cache, venv, deploy key → /workspace. Tools → reinstalled by scripts/pod_bootstrap.sh.

## Two different SSH keys (don't mix them up)
| Key | Direction | Lives | Registered at |
|---|---|---|---|
| Personal key (laptop) | laptop → pod | ~/.ssh/id_ed25519 (your laptop) | RunPod → Settings → SSH Public Keys |
| Deploy key | pod → GitHub, this repo only | /workspace/.ssh/knr_deploy | GitHub repo → Settings → Deploy keys (write access) |

## One-time setup
1. Network volume: 100 GB, in a data centre that has A40 and also A100/H100 (so you can upgrade later without moving data).
2. Deploy pod: A40, template "RunPod PyTorch" (CUDA 12.x), attach the volume at /workspace, expose SSH.
3. SSH in from Windows Terminal (command shown on the pod's Connect tab).
4. Deploy key, on the pod:
   ```
   mkdir -p /workspace/.ssh && ssh-keygen -t ed25519 -f /workspace/.ssh/knr_deploy -N "" -C "runpod-knr"
   cat /workspace/.ssh/knr_deploy.pub     # paste into GitHub → repo → Settings → Deploy keys → Allow write access
   ```
5. Clone and configure:
   ```
   cd /workspace
   GIT_SSH_COMMAND="ssh -i /workspace/.ssh/knr_deploy -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
     git clone git@github.com:hbk008/knowing-not-refusing.git
   cd knowing-not-refusing
   git config user.name "Harshit Bokadia"; git config user.email "<your GitHub email or noreply>"
   bash scripts/pod_bootstrap.sh && source ~/.bashrc
   ```
6. `tmux new -s main`, then `claude` → log in with your Claude account in the browser link it prints.

## Every session
- Start pod → SSH in → `bash scripts/pod_bootstrap.sh` (new pod only) → `tmux attach -t main || tmux new -s main` → `claude`.
- End: Claude Code writes the handoff and pushes → you pull with GitHub Desktop → **stop/terminate the pod**.
- Check the RunPod billing page weekly. The volume costs money even with no pod (~$7/month for 100 GB).

## tmux in 4 keys
`Ctrl-b d` detach (job keeps running) · `tmux attach -t main` reattach · `Ctrl-b c` new window · `Ctrl-b n` next window.
