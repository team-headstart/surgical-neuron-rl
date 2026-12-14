"""Phase 1 & Phase 3b: Single-GPU GRPO trainer for Qwen3-8B supporting all 5 controlled arms.

Arms:
  - blind         : Unconstrained full-parameter GRPO (KL beta=0.01)
  - high_kl       : Unconstrained full-parameter GRPO with strong KL regularization (beta=0.10)
  - lora          : Matched-parameter-budget all-layer LoRA GRPO
  - random_mask   : Layer-stratified random MLP neuron mask (exact |S| matched control)
  - surgical_mask : J-Lens / X-Ray causal skill neuron mask S (<5% of MLP neurons)

Every arm merges cleanly into standard Hugging Face safetensors weights on save (0ms runtime overhead).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import (
    DEFAULT_WORK_DIR,
    GRPO_EPOCHS,
    GRPO_GROUP_SIZE,
    GRPO_KL_BETA_BLIND,
    GRPO_KL_BETA_HIGH,
    GRPO_LORA_LR,
    GRPO_LR,
    GRPO_MAX_NEW_TOKENS,
    GRPO_SURGICAL_LR,
    MODEL_ID,
    SEED,
)
from dataset_and_verifier import (
    build_seccodeplt_prompt,
    grade_seccodeplt_candidate,
    prepare_verified_splits,
)
from sparse_neuron import apply_neuron_mask, merge_neuron_mask, set_sparse_delta_enabled


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_chat(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def sequence_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Compute per-token log-probabilities over the generated completion tokens."""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_len - 1 : -1, :]  # [B, T_gen, V]
    target = input_ids[:, prompt_len:]              # [B, T_gen]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    gen_mask = attention_mask[:, prompt_len:].float()
    return token_lp, gen_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=["blind", "high_kl", "lora", "random_mask", "surgical_mask", "surgical_mask_v2"],
    )
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--mask-path", type=Path, default=None, help="Path to mask_S.pt or mask_random.pt")
    ap.add_argument("--epochs", type=int, default=GRPO_EPOCHS)
    ap.add_argument("--group-size", type=int, default=GRPO_GROUP_SIZE)
    ap.add_argument("--max-prompts", type=int, default=None, help="Optional cap for smoke testing")
    ap.add_argument("--save-every", type=int, default=150, help="Save periodic sparse/LoRA snapshot every N prompts")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.perf_counter()
    splits = prepare_verified_splits(args.work_dir)
    train_tasks = splits["train"][: args.max_prompts] if args.max_prompts else splits["train"]

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[grpo] Loading {args.model_id} for arm={args.arm}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # Only full-parameter arms need a separate ref_model; use 4-bit (~4.5GB) so A100-40GB never OOMs.
    # LoRA and sparse-neuron arms toggle their adapter/deltas off for exact zero-VRAM ref_lp.
    ref_model = None
    if args.arm in ("blind", "high_kl"):
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        ref_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    kl_beta = GRPO_KL_BETA_HIGH if args.arm == "high_kl" else GRPO_KL_BETA_BLIND
    lr = GRPO_LR

    if args.arm in ("blind", "high_kl"):
        # Freeze token embeddings & lm_head (standard practice in RLHF/GRPO; also saves ~2.5GB grad VRAM on A100-40GB)
        model.model.embed_tokens.weight.requires_grad_(False)
        model.lm_head.weight.requires_grad_(False)
    elif args.arm == "lora":
        from peft import LoraConfig, get_peft_model

        # Match trainable parameter count to ~2% MLP surgical mask (~108M params -> r=64 on MLP)
        lora_cfg = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.0,
            target_modules=["gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        lr = GRPO_LORA_LR
    elif args.arm in ("random_mask", "surgical_mask", "surgical_mask_v2"):
        default_name = {"surgical_mask": "mask_S.pt", "surgical_mask_v2": "mask_S_v2.pt", "random_mask": "mask_random.pt"}[args.arm]
        default_mask = args.work_dir / default_name
        mask_file = args.mask_path or default_mask
        if not mask_file.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_file}. Run 02_xray_audit.py first.")
        layer_to_neurons = torch.load(mask_file, map_location="cpu")
        n_trainable = apply_neuron_mask(model, layer_to_neurons)
        print(f"[grpo] Applied {args.arm} ({mask_file.name}): {n_trainable:,} trainable parameters", flush=True)
        lr = GRPO_SURGICAL_LR

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"[grpo] Arm={args.arm} | trainable_params={total_trainable:,} | lr={lr} | kl_beta={kl_beta}", flush=True)

    if args.arm in ("blind", "high_kl"):
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    log_path = args.work_dir / f"train_{args.arm}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(train_tasks)))
        rng.shuffle(order)

        pbar = tqdm(order, desc=f"GRPO {args.arm} ep {epoch + 1}/{args.epochs}")
        for idx in pbar:
            task = train_tasks[idx]
            prompt_text = format_chat(tokenizer, build_seccodeplt_prompt(task))
            enc = tokenizer([prompt_text], return_tensors="pt", truncation=True, max_length=1536).to(model.device)
            prompt_len = enc["input_ids"].shape[1]

            # 1. Sample G rollouts from current policy
            model.eval()
            model.config.use_cache = True
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=GRPO_MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=args.group_size,
                    pad_token_id=tokenizer.pad_token_id,
                )
            model.config.use_cache = False
            model.train()

            # Build attention mask over generated rollouts (mask past first EOS)
            gen_part = gen_ids[:, prompt_len:]
            eos_mask = (gen_part == tokenizer.eos_token_id).cumsum(dim=1) > 1
            gen_attn = (~eos_mask).long()
            full_attn = torch.cat([torch.ones((args.group_size, prompt_len), dtype=torch.long, device=model.device), gen_attn], dim=1)

            completions = [tokenizer.decode(row[prompt_len:], skip_special_tokens=True) for row in gen_ids]
            grades = [grade_seccodeplt_candidate(task, c) for c in completions]
            rewards = torch.tensor([g["reward"] for g in grades], dtype=torch.float32, device=model.device)

            mean_r = rewards.mean()
            std_r = rewards.std().clamp(min=1e-4)
            advantages = (rewards - mean_r) / std_r

            # Skip zero-variance groups (all pass or all fail identically -> zero policy gradient)
            if float(rewards.std().item()) < 1e-6:
                step += 1
                continue

            # 2. Microbatch over the G rollouts (1 at a time for both ref_lp and pol_lp -> 8x lower logit VRAM)
            optimizer.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            total_kl_val = 0.0

            mb = 1
            for s in range(0, args.group_size, mb):
                ids_mb = gen_ids[s : s + mb]
                attn_mb = full_attn[s : s + mb]
                adv_mb = advantages[s : s + mb]

                with torch.no_grad():
                    if args.arm == "lora":
                        with model.disable_adapter():
                            ref_mb, _ = sequence_logprobs(model, ids_mb, attn_mb, prompt_len)
                    elif args.arm in ("random_mask", "surgical_mask", "surgical_mask_v2"):
                        set_sparse_delta_enabled(model, False)
                        ref_mb, _ = sequence_logprobs(model, ids_mb, attn_mb, prompt_len)
                        set_sparse_delta_enabled(model, True)
                    else:
                        ref_mb, _ = sequence_logprobs(ref_model, ids_mb, attn_mb, prompt_len)

                pol_lp, mask_mb = sequence_logprobs(model, ids_mb, attn_mb, prompt_len)
                # Unbiased per-token KL estimator: exp(ref - pol) - (ref - pol) - 1
                log_ratio = ref_mb - pol_lp
                kl_per_tok = torch.exp(log_ratio.clamp(-10, 10)) - log_ratio - 1.0

                tok_count = mask_mb.sum(dim=1).clamp(min=1.0)
                pg_loss = -((pol_lp * mask_mb).sum(dim=1) / tok_count) * adv_mb
                kl_loss = (kl_per_tok * mask_mb).sum(dim=1) / tok_count
                loss = (pg_loss + kl_beta * kl_loss).mean() * (len(adv_mb) / args.group_size)
                loss.backward()

                total_loss_val += float(loss.item())
                total_kl_val += float(kl_loss.mean().item()) * (len(adv_mb) / args.group_size)

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            del gen_ids, full_attn
            torch.cuda.empty_cache()
            step += 1

            # Periodic lightweight snapshot (sparse deltas only -> <1s, ~216MB)
            if args.save_every > 0 and (step % args.save_every == 0) and args.arm in ("random_mask", "surgical_mask", "surgical_mask_v2"):
                snap_dir = args.work_dir / "snapshots" / args.arm
                snap_dir.mkdir(parents=True, exist_ok=True)
                deltas = {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                    if k.endswith(".delta")
                }
                torch.save({"step": step, "deltas": deltas}, snap_dir / f"step_{step}.pt")

            pass_rate = sum(int(g["both_pass"]) for g in grades) / len(grades)
            pbar.set_postfix(r=f"{mean_r.item():.2f}", pass_r=f"{pass_rate:.2f}", kl=f"{total_kl_val:.3f}")
            with log_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": step,
                            "epoch": epoch,
                            "task_id": str(task["id"]),
                            "mean_reward": round(float(mean_r.item()), 4),
                            "both_pass_rate": round(pass_rate, 4),
                            "loss": round(total_loss_val, 5),
                            "kl": round(total_kl_val, 5),
                        }
                    )
                    + "\n"
                )

    # Merge sparse/LoRA wrappers cleanly into standard safetensors weights
    if args.arm == "lora":
        model = model.merge_and_unload()
    elif args.arm in ("random_mask", "surgical_mask", "surgical_mask_v2"):
        merge_neuron_mask(model)

    ckpt_dir = args.work_dir / "checkpoints" / args.arm
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_dir)
    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[grpo] Saved merged checkpoint for arm={args.arm} -> {ckpt_dir} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
