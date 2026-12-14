#!/usr/bin/env bash
# End-to-end Google Colab CLI launcher for the Qwen3-8B Surgical Neuron-Mask RL experiment.
# Usage:
#   ./run_colab.sh setup          # Spin up A100 session (or reuse existing), upload scripts, install deps
#   ./run_colab.sh sync           # Re-upload scripts to existing session
#   ./run_colab.sh phase0         # Run frozen Base Qwen3-8B baseline evals
#   ./run_colab.sh phase1         # Run Arm 1 (Blind RL) + eval
#   ./run_colab.sh phase2         # Run Weight-Diff X-Ray + J-Lens audit -> mask_S.pt & mask_random.pt
#   ./run_colab.sh phase3         # Run Causal Verify (Transplant/Ablate) + Controlled Arms
#   ./run_colab.sh phase4         # Run final held-out evals + paired McNemar/bootstrap stats & figures
#   ./run_colab.sh download       # Download results & figures locally

set -euo pipefail

COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"
SESSION="${COLAB_SESSION:-surgical-rl-qwen3}"
GPU="${COLAB_GPU:-A100}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_DIR="/content/surgical_rl"
WORK_DIR="/content/surgical_rl/out"

run_remote() {
  local code="$1"
  "$COLAB" exec --session "$SESSION" --timeout 0 <<< "$code"
}

upload_scripts() {
  local b64
  b64=$(tar -czf - -C "$SCRIPT_DIR" config.py dataset_and_verifier.py sparse_neuron.py 00_eval.py 01_train_grpo.py 02_xray_audit.py 03_causal_verify.py 04_final_eval_and_stats.py requirements.txt | base64 | tr -d '\n')
  run_remote "import base64, io, os, tarfile
os.makedirs('$REMOTE_DIR', exist_ok=True)
data = base64.b64decode('$b64')
with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
    tf.extractall('$REMOTE_DIR')
print('UPLOADED:', sorted(os.listdir('$REMOTE_DIR')))"
}

cmd="${1:-help}"

case "$cmd" in
  setup)
    echo "[colab] Creating $GPU session: $SESSION"
    "$COLAB" new --session "$SESSION" --gpu "$GPU"
    run_remote "import torch; print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
    upload_scripts
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', '$REMOTE_DIR/requirements.txt']); print('DEPS_OK')"
    echo "[colab] Setup complete on $SESSION."
    ;;

  sync)
    run_remote "import torch; print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
    upload_scripts
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', '$REMOTE_DIR/requirements.txt']); print('DEPS_OK')"
    echo "[colab] Synced scripts & deps on $SESSION."
    ;;

  phase0)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/00_eval.py', '--arm', 'base', '--work-dir', '$WORK_DIR', '--include-val'])"
    ;;

  phase1)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/01_train_grpo.py', '--arm', 'blind', '--work-dir', '$WORK_DIR'])"
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/00_eval.py', '--arm', 'blind', '--model-path', '$WORK_DIR/checkpoints/blind', '--work-dir', '$WORK_DIR', '--include-val'])"
    ;;

  phase2)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/02_xray_audit.py', '--work-dir', '$WORK_DIR'])"
    ;;

  phase3)
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/03_causal_verify.py', '--work-dir', '$WORK_DIR'])"
    for arm in surgical_mask random_mask lora high_kl; do
      echo "[colab] Training arm=$arm..."
      run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/01_train_grpo.py', '--arm', '$arm', '--work-dir', '$WORK_DIR'])"
    done
    ;;

  phase4)
    for arm in transplant surgical_mask random_mask lora high_kl; do
      echo "[colab] Evaluating arm=$arm..."
      run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/00_eval.py', '--arm', '$arm', '--model-path', '$WORK_DIR/checkpoints/$arm', '--work-dir', '$WORK_DIR'])"
    done
    run_remote "import subprocess, sys; subprocess.check_call([sys.executable, '$REMOTE_DIR/04_final_eval_and_stats.py', '--work-dir', '$WORK_DIR'])"
    ;;

  download)
    mkdir -p "$SCRIPT_DIR/out/figures"
    for f in final_report.json xray_diff.json jlens_table.json causal_verify_meta.json splits.json; do
      "$COLAB" download --session "$SESSION" "surgical_rl/out/$f" "$SCRIPT_DIR/out/$f" || true
    done
    for fig in pareto_frontier.png xray_layer_map.png; do
      "$COLAB" download --session "$SESSION" "surgical_rl/out/figures/$fig" "$SCRIPT_DIR/out/figures/$fig" || true
    done
    echo "[colab] Downloaded artifacts to $SCRIPT_DIR/out"
    ;;

  *)
    echo "Usage: $0 {setup|sync|phase0|phase1|phase2|phase3|phase4|download}"
    exit 1
    ;;
esac
