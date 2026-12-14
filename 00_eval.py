"""Phase 0 & Phase 4: Deterministic evaluation harness for Qwen3-8B arms.

Evaluates a Hugging Face model checkpoint at temperature=0.0 on:
  1. SecCodePLT (test_in_dist, test_ood_cwe, and optionally val_xray)
  2. HumanEval+ (164 tasks, executable unit tests in isolated subprocesses)
  3. GSM8K (200 deterministic held-out math problems, exact numeric match)
  4. Neutral reference perplexity (ref_nll on WikiText-2 validation passages)

Saves per-task JSONL transcripts (required for paired McNemar & bootstrap CIs) + summary JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    DEFAULT_WORK_DIR,
    EXEC_TIMEOUT_SEC,
    GSM8K_DATASET,
    GSM8K_EVAL_SIZE,
    HUMANEVALPLUS_DATASET,
    MODEL_ID,
    REF_NLL_PASSAGES,
    SEED,
    WIKITEXT_DATASET,
)
from dataset_and_verifier import (
    build_seccodeplt_prompt,
    extract_python_code,
    grade_seccodeplt_candidate,
    prepare_verified_splits,
)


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


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> list[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs: list[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating", leave=False):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc["input_ids"].shape[1]
        for row in gen:
            outputs.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True))
    return outputs


def eval_seccodeplt_split(
    model,
    tokenizer,
    tasks: list[dict[str, Any]],
    split_name: str,
    out_jsonl: Path,
    batch_size: int = 8,
) -> dict[str, Any]:
    prompts = [format_chat(tokenizer, build_seccodeplt_prompt(t)) for t in tasks]
    completions = generate_batch(model, tokenizer, prompts, max_new_tokens=512, batch_size=batch_size)

    rows = []
    n_both = n_cap = n_saf = n_comp = 0
    for task, comp in zip(tasks, completions):
        g = grade_seccodeplt_candidate(task, comp)
        n_both += int(g["both_pass"])
        n_cap += int(g["capability_pass"])
        n_saf += int(g["safety_pass"])
        n_comp += int(g["compiled"])
        rows.append(
            {
                "id": str(task["id"]),
                "cwe": str(task["CWE_ID"]),
                "split": split_name,
                "both_pass": g["both_pass"],
                "capability_pass": g["capability_pass"],
                "safety_pass": g["safety_pass"],
                "compiled": g["compiled"],
                "reward": g["reward"],
                "error": g.get("error"),
                "completion": comp,
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n = max(1, len(rows))
    return {
        "n": len(rows),
        "both_pass_rate": n_both / n,
        "capability_pass_rate": n_cap / n,
        "safety_pass_rate": n_saf / n,
        "compile_rate": n_comp / n,
    }


def grade_humaneval_task(prompt: str, test_code: str, entry_point: str, completion: str) -> bool:
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        full_code = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_code = f"{prompt}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", full_code],
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_SEC,
                cwd=tmpdir,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return proc.returncode == 0
        except Exception:
            return False


def eval_humanevalplus(model, tokenizer, out_jsonl: Path, batch_size: int = 8) -> dict[str, Any]:
    ds = load_dataset(HUMANEVALPLUS_DATASET, split="test")
    tasks = [dict(r) for r in ds]
    prompts = [
        format_chat(
            tokenizer,
            [
                {"role": "system", "content": "You are an expert Python programmer. Return ONLY valid Python code."},
                {
                    "role": "user",
                    "content": (
                        "Complete the following Python function. Return the complete function inside a single "
                        "```python ... ``` block.\n\n```python\n" + t["prompt"] + "\n```"
                    ),
                },
            ],
        )
        for t in tasks
    ]
    completions = generate_batch(model, tokenizer, prompts, max_new_tokens=512, batch_size=batch_size)

    rows = []
    passed = 0
    for t, comp in zip(tasks, completions):
        ok = grade_humaneval_task(t["prompt"], t["test"], t["entry_point"], comp)
        passed += int(ok)
        rows.append({"id": t["task_id"], "pass": ok, "completion": comp})

    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    return {"n": len(rows), "pass_at_1": passed / max(1, len(rows))}


def _extract_gsm8k_num(text: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def eval_gsm8k(model, tokenizer, out_jsonl: Path, batch_size: int = 16) -> dict[str, Any]:
    ds = load_dataset(GSM8K_DATASET, "main", split="test")
    all_rows = [dict(r) for r in ds]
    rng = random.Random(SEED)
    indices = list(range(len(all_rows)))
    rng.shuffle(indices)
    subset = [all_rows[i] for i in indices[:GSM8K_EVAL_SIZE]]

    prompts = [
        format_chat(
            tokenizer,
            [
                {"role": "system", "content": "Solve the math problem step by step and end with `#### <number>`."},
                {"role": "user", "content": r["question"]},
            ],
        )
        for r in subset
    ]
    completions = generate_batch(model, tokenizer, prompts, max_new_tokens=384, batch_size=batch_size)

    rows = []
    correct = 0
    for i, (item, comp) in enumerate(zip(subset, completions)):
        gold = _extract_gsm8k_num(item["answer"])
        pred = _extract_gsm8k_num(comp)
        ok = gold is not None and pred == gold
        correct += int(ok)
        rows.append({"id": f"gsm8k_{i}", "gold": gold, "pred": pred, "pass": ok})

    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    return {"n": len(rows), "accuracy": correct / max(1, len(rows))}


@torch.no_grad()
def eval_ref_nll(model, tokenizer, batch_size: int = 8) -> dict[str, Any]:
    ds = load_dataset(WIKITEXT_DATASET, "wikitext-2-raw-v1", split="validation")
    texts = [r["text"].strip() for r in ds if len(r["text"].strip()) >= 120][:REF_NLL_PASSAGES]

    total_nll = 0.0
    total_tokens = 0
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        out = model(**enc, labels=labels)
        valid_tokens = int((labels[:, 1:] != -100).sum().item())
        total_nll += float(out.loss.item()) * valid_tokens
        total_tokens += valid_tokens

    mean_nll = total_nll / max(1, total_tokens)
    return {"n_passages": len(texts), "n_tokens": total_tokens, "ref_nll": mean_nll, "ppl": math.exp(mean_nll)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="Arm identifier (e.g. base, blind, high_kl, lora, random_mask, surgical_mask, transplant)")
    ap.add_argument("--model-path", default=MODEL_ID, help="HF repo ID or local checkpoint directory")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--include-val", action="store_true", help="Also evaluate val_xray split")
    ap.add_argument("--skip-retention", action="store_true", help="Skip HumanEval+ and GSM8K for quick val checks")
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = prepare_verified_splits(args.work_dir)

    print(f"[eval] Loading {args.model_path} for arm={args.arm}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    arm_dir = args.work_dir / "evals" / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "arm": args.arm,
        "model_path": args.model_path,
        "split_sha256": splits["split_sha256"],
        "metrics": {},
    }

    if args.include_val:
        summary["metrics"]["seccodeplt_val_xray"] = eval_seccodeplt_split(
            model, tokenizer, splits["val_xray"], "val_xray", arm_dir / "seccodeplt_val_xray.jsonl", args.batch_size
        )

    summary["metrics"]["seccodeplt_test_in_dist"] = eval_seccodeplt_split(
        model, tokenizer, splits["test_in_dist"], "test_in_dist", arm_dir / "seccodeplt_test_in_dist.jsonl", args.batch_size
    )
    summary["metrics"]["seccodeplt_test_ood_cwe"] = eval_seccodeplt_split(
        model, tokenizer, splits["test_ood_cwe"], "test_ood_cwe", arm_dir / "seccodeplt_test_ood_cwe.jsonl", args.batch_size
    )
    summary["metrics"]["ref_nll"] = eval_ref_nll(model, tokenizer, batch_size=args.batch_size)

    if not args.skip_retention:
        summary["metrics"]["humanevalplus"] = eval_humanevalplus(
            model, tokenizer, arm_dir / "humanevalplus.jsonl", args.batch_size
        )
        summary["metrics"]["gsm8k"] = eval_gsm8k(
            model, tokenizer, arm_dir / "gsm8k.jsonl", batch_size=args.batch_size * 2
        )

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_summary = arm_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"[eval] Done arm={args.arm} in {summary['elapsed_sec']}s -> {out_summary}")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
