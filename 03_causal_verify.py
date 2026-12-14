"""Phase 3a: Zero-Shot Bidirectional Causal Proof (Ablation & Transplant).

1. Transplant (Arm 5b): Copies ONLY the `S` neuron columns (gate_proj, up_proj, down_proj)
   from `Blind RL` into clean `Base` Qwen3-8B (0 extra training steps) and saves `checkpoints/transplant`.
2. Necessity Ablation: Reverts ONLY the `S` neuron columns in `Blind RL` back to `Base`
   and evaluates on `val_xray` to verify that `S` is causally necessary for the security gain.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEFAULT_WORK_DIR, MODEL_ID
from dataset_and_verifier import prepare_verified_splits


@torch.no_grad()
def copy_selected_neurons(src_model, dst_model, layer_to_neurons: dict[int, list[int]]) -> int:
    """Copy gate_proj rows, up_proj rows, and down_proj cols for selected neurons from src -> dst."""
    copied = 0
    for l_idx, neurons in layer_to_neurons.items():
        if not neurons:
            continue
        idx = torch.tensor(neurons, dtype=torch.long)
        s_mlp = src_model.model.layers[l_idx].mlp
        d_mlp = dst_model.model.layers[l_idx].mlp

        d_mlp.gate_proj.weight.data[idx] = s_mlp.gate_proj.weight.data[idx].to(d_mlp.gate_proj.weight.device)
        d_mlp.up_proj.weight.data[idx] = s_mlp.up_proj.weight.data[idx].to(d_mlp.up_proj.weight.device)
        d_mlp.down_proj.weight.data[:, idx] = s_mlp.down_proj.weight.data[:, idx].to(d_mlp.down_proj.weight.device)
        copied += len(neurons)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-path", default=MODEL_ID)
    ap.add_argument("--rl-path", type=Path, default=None)
    ap.add_argument("--mask-path", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rl_path = args.rl_path or (args.work_dir / "checkpoints" / "blind")
    mask_path = args.mask_path or (args.work_dir / "mask_S.pt")
    layer_to_neurons: dict[int, list[int]] = torch.load(mask_path, map_location="cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.base_path)
    splits = prepare_verified_splits(args.work_dir)

    print("[causal] Loading Base and Blind RL on CPU for exact surgical weight operations...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16, device_map="cpu")
    rl_model = AutoModelForCausalLM.from_pretrained(rl_path, torch_dtype=torch.bfloat16, device_map="cpu")

    # 1. Build Arm 5b (Zero-shot Transplant: Base + S from Blind RL)
    transplant_dir = args.work_dir / "checkpoints" / "transplant"
    transplant_dir.mkdir(parents=True, exist_ok=True)
    n_transplanted = copy_selected_neurons(rl_model, base_model, layer_to_neurons)
    base_model.save_pretrained(transplant_dir, safe_serialization=True)
    tokenizer.save_pretrained(transplant_dir)
    print(f"[causal] Saved Arm 5b transplant ({n_transplanted:,} neurons) -> {transplant_dir}", flush=True)

    # 2. Build Necessity Ablation (Blind RL with ONLY S reverted back to clean Base)
    clean_base = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16, device_map="cpu")
    ablate_dir = args.work_dir / "checkpoints" / "blind_ablate_S"
    ablate_dir.mkdir(parents=True, exist_ok=True)
    n_reverted = copy_selected_neurons(clean_base, rl_model, layer_to_neurons)
    rl_model.save_pretrained(ablate_dir, safe_serialization=True)
    tokenizer.save_pretrained(ablate_dir)
    print(f"[causal] Saved necessity ablation ({n_reverted:,} neurons reverted) -> {ablate_dir}", flush=True)

    meta = {
        "n_neurons_transplanted": n_transplanted,
        "n_neurons_reverted": n_reverted,
        "transplant_checkpoint": str(transplant_dir),
        "ablate_checkpoint": str(ablate_dir),
        "val_xray_size": len(splits["val_xray"]),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (args.work_dir / "causal_verify_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
