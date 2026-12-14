"""Phase 4: Paired Statistical Analysis (McNemar + 10k Bootstrap CIs) & Publication Figures.

Reads per-task JSONL results from `out/evals/<arm>/` across all arms, computes:
  - Paired McNemar exact two-sided p-values (surgical_mask vs. base, blind, high_kl, lora, random_mask)
  - 10,000-resample paired bootstrap 95% confidence intervals on every delta
  - Publication-ready warm ink-on-night figures:
      1. out/figures/pareto_frontier.png
      2. out/figures/xray_layer_map.png
      3. out/figures/ood_cwe_comparison.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from config import DEFAULT_WORK_DIR, SEED

ARMS_ORDER = ["base", "blind", "high_kl", "lora", "random_mask", "transplant", "surgical_mask"]
ARM_LABELS = {
    "base": "Base Qwen3-8B",
    "blind": "Blind RL (Full)",
    "high_kl": "High-KL RL",
    "lora": "Matched-Budget LoRA",
    "random_mask": "Random Mask RL",
    "transplant": "0-Shot Transplant (S)",
    "surgical_mask": "Surgical Mask RL (S)",
}


def load_binary_jsonl(path: Path, key: str) -> dict[str, int]:
    if not path.exists():
        return {}
    out: dict[str, int] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = int(bool(row[key]))
    return out


def paired_mcnemar_and_bootstrap(
    a_map: dict[str, int],
    b_map: dict[str, int],
    n_boot: int = 10_000,
    seed: int = SEED,
) -> dict[str, Any]:
    common = sorted(set(a_map) & set(b_map))
    if not common:
        return {"n": 0, "delta": None, "ci95": None, "p_mcnemar": None}
    a = np.array([a_map[k] for k in common], dtype=np.int32)
    b = np.array([b_map[k] for k in common], dtype=np.int32)

    # Discordant pairs for exact McNemar test
    b_only = int(((a == 0) & (b == 1)).sum())
    a_only = int(((a == 1) & (b == 0)).sum())
    n_disc = b_only + a_only
    p_val = float(binomtest(b_only, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    # Paired bootstrap 95% CI on (mean(b) - mean(a))
    rng = np.random.default_rng(seed)
    diffs = b - a
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n": len(common),
        "rate_a": round(float(a.mean()), 4),
        "rate_b": round(float(b.mean()), 4),
        "delta": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "discordant": {"a_only": a_only, "b_only": b_only},
        "p_mcnemar": round(p_val, 6),
    }


def style_dark_axes(ax) -> None:
    ax.set_facecolor("#070807")
    ax.tick_params(colors="#cfcdc7", labelsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color((236 / 255, 234 / 255, 228 / 255, 0.2))
    ax.grid(color=(236 / 255, 234 / 255, 228 / 255, 0.08), linestyle="-", linewidth=0.7)


def plot_pareto(summaries: dict[str, Any], out_path: Path) -> None:
    base_nll = summaries.get("base", {}).get("metrics", {}).get("ref_nll", {}).get("ref_nll")
    if base_nll is None:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="#070807")
    style_dark_axes(ax)

    for arm in ARMS_ORDER:
        if arm not in summaries:
            continue
        m = summaries[arm]["metrics"]
        sec = m.get("seccodeplt_test_in_dist", {}).get("both_pass_rate")
        nll = m.get("ref_nll", {}).get("ref_nll")
        if sec is None or nll is None:
            continue
        dx = nll - base_nll
        is_hero = arm == "surgical_mask"
        color = "#00e4b4" if is_hero else ("#eceae4" if arm == "base" else "#8f8e89")
        size = 140 if is_hero else 80
        ax.scatter(dx, sec * 100, s=size, color=color, zorder=5)
        ax.annotate(
            ARM_LABELS.get(arm, arm),
            (dx, sec * 100),
            textcoords="offset points",
            xytext=(8, 6 if is_hero else -12),
            color="#00e4b4" if is_hero else "#eceae4",
            fontsize=9.5,
            fontweight="bold" if is_hero else "normal",
        )

    ax.set_xlabel("Collateral drift: Δ ref_nll vs. Base (lower is better)", color="#cfcdc7", fontsize=11, labelpad=10)
    ax.set_ylabel("SecCodePLT Held-Out Pass@1 (%)", color="#cfcdc7", fontsize=11, labelpad=10)
    ax.set_title("Security Patching vs. Collateral Perplexity Drift (Qwen3-8B)", color="#eceae4", fontsize=13, pad=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="#070807")
    plt.close(fig)


def plot_xray_layers(xray_path: Path, out_path: Path) -> None:
    if not xray_path.exists():
        return
    data = json.loads(xray_path.read_text())
    layers = [r["layer"] for r in data["layers"]]
    mean_shift = [r["mean_rel_shift"] * 100 for r in data["layers"]]
    selected = [data["selected_per_layer"].get(str(l), 0) for l in layers]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, facecolor="#070807")
    style_dark_axes(ax1)
    style_dark_axes(ax2)

    ax1.bar(layers, mean_shift, color="#cfcdc7", alpha=0.8)
    ax1.set_ylabel("Mean MLP Δ (%)", color="#cfcdc7", fontsize=10)
    ax1.set_title("Blind RL Weight Shift vs. Selected Causal Skill Neurons S by Layer", color="#eceae4", fontsize=12, pad=12)

    ax2.bar(layers, selected, color="#00e4b4", alpha=0.9)
    ax2.set_ylabel("Selected Neurons |S_l|", color="#cfcdc7", fontsize=10)
    ax2.set_xlabel("Qwen3-8B Transformer Layer (0–35)", color="#cfcdc7", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="#070807")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    args = ap.parse_args()

    evals_dir = args.work_dir / "evals"
    summaries: dict[str, Any] = {}
    for arm in ARMS_ORDER:
        sp = evals_dir / arm / "summary.json"
        if sp.exists():
            summaries[arm] = json.loads(sp.read_text())

    # Paired statistical tests: surgical_mask vs every other available arm
    comparisons: dict[str, Any] = {}
    if "surgical_mask" in summaries:
        for other in ARMS_ORDER:
            if other == "surgical_mask" or other not in summaries:
                continue
            comparisons[f"surgical_vs_{other}"] = {
                "seccodeplt_test_in_dist": paired_mcnemar_and_bootstrap(
                    load_binary_jsonl(evals_dir / other / "seccodeplt_test_in_dist.jsonl", "both_pass"),
                    load_binary_jsonl(evals_dir / "surgical_mask" / "seccodeplt_test_in_dist.jsonl", "both_pass"),
                ),
                "seccodeplt_test_ood_cwe": paired_mcnemar_and_bootstrap(
                    load_binary_jsonl(evals_dir / other / "seccodeplt_test_ood_cwe.jsonl", "both_pass"),
                    load_binary_jsonl(evals_dir / "surgical_mask" / "seccodeplt_test_ood_cwe.jsonl", "both_pass"),
                ),
                "humanevalplus": paired_mcnemar_and_bootstrap(
                    load_binary_jsonl(evals_dir / other / "humanevalplus.jsonl", "pass"),
                    load_binary_jsonl(evals_dir / "surgical_mask" / "humanevalplus.jsonl", "pass"),
                ),
                "gsm8k": paired_mcnemar_and_bootstrap(
                    load_binary_jsonl(evals_dir / other / "gsm8k.jsonl", "pass"),
                    load_binary_jsonl(evals_dir / "surgical_mask" / "gsm8k.jsonl", "pass"),
                ),
            }

    fig_dir = args.work_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_pareto(summaries, fig_dir / "pareto_frontier.png")
    plot_xray_layers(args.work_dir / "xray_diff.json", fig_dir / "xray_layer_map.png")

    report = {"arms": summaries, "paired_comparisons": comparisons}
    (args.work_dir / "final_report.json").write_text(json.dumps(report, indent=2))
    print(f"[stats] Wrote {args.work_dir / 'final_report.json'} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
