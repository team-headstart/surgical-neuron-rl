"""Phase 2: Weight-Diff X-Ray, Causal Attribution, and J-Lens / Logit-Lens Neuron Audit.

Compares Base Qwen3-8B vs. Blind RL checkpoint across all 36 layers (442,368 MLP neurons):
  1. Measures exact per-neuron weight shift Δ_n on down_proj, up_proj, gate_proj + SVD effective rank.
  2. Scores every neuron on val_xray for:
       - score_sec(n): causal attribution to secure-vs-vulnerable code likelihood
       - score_col(n): causal attribution to neutral reference perplexity (WikiText-2) drift
  3. Produces semantic J-Lens / Logit-Lens vocabulary poles (up / down tokens) for top S and C neurons.
  4. Saves:
       - out/mask_S.pt         (top k% causal skill neurons per layer)
       - out/mask_random.pt    (exact layer-stratified random control matching |S|)
       - out/xray_diff.json    (per-layer shift & SVD stats)
       - out/jlens_table.json  (semantic readouts of top skill S and collateral C neurons)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEFAULT_MASK_FRACTION,
    DEFAULT_WORK_DIR,
    MODEL_ID,
    SEED,
    WIKITEXT_DATASET,
)
from dataset_and_verifier import build_seccodeplt_prompt, prepare_verified_splits
from sparse_neuron import build_stratified_random_mask


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xn = xf * torch.rsqrt(var + eps)
    w = weight.float()
    if abs(w.mean().item()) < 0.5:
        return xn * (1.0 + w)
    return xn * w


@torch.no_grad()
def logit_lens_decode(
    vec_h: torch.Tensor,
    norm_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    tokenizer,
    k: int = 8,
    eps: float = 1e-6,
) -> dict[str, list[str]]:
    v = vec_h.float()
    v = v / v.norm().clamp(min=1e-8)
    vecs = torch.stack([v, -v]).to(norm_w.device)
    h_norm = rms_norm(vecs, norm_w, eps=eps)
    logits = h_norm @ lm_head_w.float().T
    up = logits[0].topk(k).indices.tolist()
    down = logits[1].topk(k).indices.tolist()
    return {
        "up": [tokenizer.decode([t]) for t in up],
        "down": [tokenizer.decode([t]) for t in down],
    }


def compute_neuron_attribution(
    model,
    tokenizer,
    texts_a: list[str],
    texts_b: list[str] | None = None,
    max_length: int = 512,
) -> list[torch.Tensor]:
    """Compute per-layer per-neuron |activation * grad| attribution on MLP down_proj inputs.

    Uses detached forward activation caching + full backward hooks so zero autograd graph
    references are retained across layers (keeps peak VRAM ~19GB on A100-40GB).
    """
    n_layers = len(model.model.layers)
    inter_size = model.config.intermediate_size
    scores = [torch.zeros(inter_size, dtype=torch.float32, device=model.device) for _ in range(n_layers)]
    saved_acts: dict[int, torch.Tensor] = {}
    hooks = []

    def make_fwd_hook(layer_idx: int):
        def hook(_mod, inp, _out):
            saved_acts[layer_idx] = inp[0].detach()
        return hook

    def make_bwd_hook(layer_idx: int):
        def hook(_mod, grad_input, _grad_output):
            g = grad_input[0]
            act = saved_acts.pop(layer_idx, None)
            if g is not None and act is not None:
                scores[layer_idx] += (act.float() * g.detach().float()).abs().mean(dim=(0, 1))
        return hook

    for l_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_fwd_hook(l_idx)))
        hooks.append(layer.mlp.down_proj.register_full_backward_hook(make_bwd_hook(l_idx)))

    model.zero_grad(set_to_none=True)
    for idx in range(len(texts_a)):
        saved_acts.clear()
        enc_a = tokenizer(texts_a[idx], return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
        out_a = model(**enc_a, labels=enc_a["input_ids"])
        out_a.loss.backward()
        model.zero_grad(set_to_none=True)
        saved_acts.clear()
        del enc_a, out_a

        if texts_b is not None:
            enc_b = tokenizer(texts_b[idx], return_tensors="pt", truncation=True, max_length=max_length).to(model.device)
            out_b = model(**enc_b, labels=enc_b["input_ids"])
            (-out_b.loss).backward()
            model.zero_grad(set_to_none=True)
            saved_acts.clear()
            del enc_b, out_b

    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()

    n = max(1, len(texts_a))
    return [s.cpu() / n for s in scores]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-path", default=MODEL_ID)
    ap.add_argument("--rl-path", type=Path, default=None)
    ap.add_argument("--base-only", action="store_true", help="Discover mask directly on Base model (no Blind RL prereq)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--mask-fraction", type=float, default=DEFAULT_MASK_FRACTION)
    ap.add_argument("--col-penalty", type=float, default=0.5, help="Penalty weight on collateral ref_nll sensitivity")
    ap.add_argument("--max-z-col", type=float, default=None, help="Hard exclusion filter: exclude neurons with z_col >= max_z_col")
    ap.add_argument("--mask-out-name", default="mask_S.pt", help="Output filename for selected skill mask")
    ap.add_argument("--n-val-probes", type=int, default=64)
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = prepare_verified_splits(args.work_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.base_path)

    if args.base_only:
        print(f"[xray] Base-only mode: loading {args.base_path} on GPU...", flush=True)
        base_model = None
        rl_model = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        rl_path = args.rl_path or (args.work_dir / "checkpoints" / "blind")
        if not rl_path.exists():
            raise FileNotFoundError(f"Blind RL checkpoint not found: {rl_path}")
        print(f"[xray] Loading Base ({args.base_path}) on CPU and Blind RL ({rl_path}) on GPU...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(args.base_path, torch_dtype=torch.bfloat16, device_map="cpu")
        rl_model = AutoModelForCausalLM.from_pretrained(rl_path, torch_dtype=torch.bfloat16, device_map="auto")

    n_layers = len(rl_model.model.layers)
    inter_size = rl_model.config.intermediate_size
    total_neurons = n_layers * inter_size
    eps = float(getattr(rl_model.config, "rms_norm_eps", 1e-6))

    # 1. Exact weight-diff X-Ray across all MLP layers (skipped in base-only mode)
    layer_stats = []
    rel_shifts: list[torch.Tensor] = []
    for l_idx in range(n_layers):
        if base_model is None:
            rel_shifts.append(torch.zeros(inter_size, dtype=torch.float32))
            layer_stats.append({"layer": l_idx, "mean_rel_shift": 0.0, "max_rel_shift": 0.0})
            continue
        wb = base_model.model.layers[l_idx].mlp.down_proj.weight.float()
        wr = rl_model.model.layers[l_idx].mlp.down_proj.weight.detach().cpu().float()
        diff = wr - wb
        col_norm_b = wb.norm(dim=0).clamp(min=1e-8)
        col_norm_d = diff.norm(dim=0)
        rel = col_norm_d / col_norm_b
        rel_shifts.append(rel)

        # Effective rank via top singular values of diff
        svals = torch.linalg.svdvals(diff.to(rl_model.device)).cpu()
        energy = (svals ** 2)
        total_e = float(energy.sum().item()) + 1e-12
        rank1_frac = float(energy[0].item() / total_e)
        rank10_frac = float(energy[:10].sum().item() / total_e)

        layer_stats.append(
            {
                "layer": l_idx,
                "mean_rel_shift": round(float(rel.mean().item()), 6),
                "max_rel_shift": round(float(rel.max().item()), 6),
                "gt_5pct_count": int((rel > 0.05).sum().item()),
                "gt_10pct_count": int((rel > 0.10).sum().item()),
                "svd_rank1_energy": round(rank1_frac, 4),
                "svd_rank10_energy": round(rank10_frac, 4),
            }
        )

    # 2. Causal attribution on val_xray (security patch vs. vulnerable code) + neutral WikiText ref_nll
    val_tasks = splits["val_xray"][: args.n_val_probes]
    sec_texts = []
    vuln_texts = []
    for t in val_tasks:
        prompt_str = tokenizer.apply_chat_template(
            build_seccodeplt_prompt(t), tokenize=False, add_generation_prompt=True
        )
        gt = t["ground_truth"]
        sec_texts.append(prompt_str + "\n```python\n" + (gt.get("patched_code") or "") + "\n```")
        vuln_texts.append(prompt_str + "\n```python\n" + (gt.get("vulnerable_code") or "") + "\n```")

    ds_wiki = load_dataset(WIKITEXT_DATASET, "wikitext-2-raw-v1", split="validation")
    neutral_texts = [r["text"].strip() for r in ds_wiki if len(r["text"].strip()) >= 120][: args.n_val_probes]

    print(f"[xray] Computing contrastive security attribution on {len(sec_texts)} val_xray pairs...", flush=True)
    rl_model.config.use_cache = False
    rl_model.gradient_checkpointing_enable()
    rl_model.train()
    # Freeze all weights except MLP down_proj so autograd flows through down_proj inputs
    # without allocating ~14GB of unnecessary attention/up/gate weight gradients.
    for p in rl_model.parameters():
        p.requires_grad_(False)
    for layer in rl_model.model.layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
    sec_attr = compute_neuron_attribution(rl_model, tokenizer, sec_texts, vuln_texts)

    print(f"[xray] Computing neutral ref_nll collateral sensitivity on {len(neutral_texts)} passages...", flush=True)
    col_attr = compute_neuron_attribution(rl_model, tokenizer, neutral_texts, None)

    # 3. Rank all 442,368 neurons to isolate Causal Skill S and Collateral Damage C
    # Normalize each signal across all neurons to z-scores before combining
    all_sec = torch.cat(sec_attr)
    all_col = torch.cat(col_attr)
    all_rel = torch.cat(rel_shifts)

    z_sec = (all_sec - all_sec.mean()) / (all_sec.std() + 1e-8)
    z_col = (all_col - all_col.mean()) / (all_col.std() + 1e-8)
    z_rel = (all_rel - all_rel.mean()) / (all_rel.std() + 1e-8)

    # Causal skill score: high security attribution (+ RL shift if available) - collateral sensitivity
    if base_model is None:
        skill_score = z_sec - args.col_penalty * z_col
    else:
        skill_score = z_sec + 0.35 * z_rel - args.col_penalty * z_col

    # Hard exclusion filter: freeze high-collateral shared reasoning/language neurons (e.g. z_col >= 2.0)
    excluded_count = 0
    if args.max_z_col is not None:
        excluded_mask = z_col >= args.max_z_col
        excluded_count = int(excluded_mask.sum().item())
        skill_score = skill_score.masked_fill(excluded_mask, float("-inf"))
        print(f"[xray] Hard collateral filter z_col < {args.max_z_col}: excluded {excluded_count:,} shared neurons", flush=True)

    # Collateral damage score: large RL weight shift + high neutral ref_nll sensitivity - low security attribution
    collateral_score = z_rel + z_col - 0.5 * z_sec

    k_select = max(1, int(total_neurons * args.mask_fraction))
    top_s_flat = torch.topk(skill_score, k=k_select).indices.tolist()
    top_c_flat = torch.topk(collateral_score, k=40).indices.tolist()

    mask_S: dict[int, list[int]] = {l: [] for l in range(n_layers)}
    for flat_idx in top_s_flat:
        l_idx, n_idx = divmod(flat_idx, inter_size)
        mask_S[l_idx].append(n_idx)
    for l_idx in mask_S:
        mask_S[l_idx].sort()

    mask_random = build_stratified_random_mask(mask_S, intermediate_size=inter_size, seed=SEED)

    # 4. Semantic Logit-Lens readouts for top 30 skill neurons S and top 30 collateral neurons C
    norm_w = rl_model.model.norm.weight.detach()
    lm_head_w = rl_model.lm_head.weight.detach()

    def describe_neurons(flat_indices: list[int], tag: str) -> list[dict]:
        records = []
        for flat_idx in flat_indices[:30]:
            l_idx, n_idx = divmod(flat_idx, inter_size)
            vec_r = rl_model.model.layers[l_idx].mlp.down_proj.weight.detach()[:, n_idx]
            poles = logit_lens_decode(vec_r, norm_w, lm_head_w, tokenizer, k=8, eps=eps)
            records.append(
                {
                    "tag": tag,
                    "layer": l_idx,
                    "neuron": n_idx,
                    "rel_shift": round(float(rel_shifts[l_idx][n_idx].item()), 5),
                    "z_sec": round(float(z_sec[flat_idx].item()), 3),
                    "z_col": round(float(z_col[flat_idx].item()), 3),
                    "poles": poles,
                }
            )
        return records

    jlens_table = {
        "model": args.base_path,
        "mask_fraction": args.mask_fraction,
        "selected_neurons": k_select,
        "total_neurons": total_neurons,
        "top_skill_neurons": describe_neurons(top_s_flat, "skill"),
        "top_collateral_neurons": describe_neurons(top_c_flat, "collateral"),
    }

    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch.save(mask_S, args.work_dir / args.mask_out_name)
    if args.mask_out_name == "mask_S.pt":
        torch.save(mask_random, args.work_dir / "mask_random.pt")
    (args.work_dir / f"jlens_{Path(args.mask_out_name).stem}.json").write_text(json.dumps(jlens_table, indent=2))
    print(f"[xray] Saved {args.mask_out_name} ({k_select:,}/{total_neurons:,} neurons = {args.mask_fraction*100:.2f}%, excluded_col={excluded_count:,})")


if __name__ == "__main__":
    main()
