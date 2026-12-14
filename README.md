# Surgical post-training on two percent of neurons

Full reproduction code and verified artifacts for Headstarter's study on **neuron-masked GRPO post-training** with `Qwen/Qwen3-8B` on deterministic Python security benchmarks ([headstarter.co/research/surgical-neuron-rl](https://www.headstarter.co/research/surgical-neuron-rl)).

## Headline findings

Auditing an unconstrained GRPO weight diff across all **442,368 MLP neurons** of `Qwen/Qwen3-8B`, selecting the **8,847 neurons (2.00%)** carrying causal security signal, freezing the other 98% of the model, and re-running GRPO inside that sparse subcircuit:

- Raised pass rate on **unseen vulnerability families** (`CWE-918` SSRF, `CWE-22` path traversal, `CWE-502` unsafe deserialization, `n = 100`) to **60.0%** vs **49.0%** for unconstrained Blind RL (exact paired McNemar `p = 0.00098`, 11 wins / 0 losses) and **53.0%** for a layer-matched random 2% mask (`p = 0.0156`, 7 wins / 0 losses).
- Raised unseen **security-only pass rate** from **50.0%** (Blind RL) to **78.0%** (+28.0 pts).
- Cut peak training memory from **40+ GB** (requiring an A100) to **18.7 GB** (fits on a single 24 GB L4 GPU) and reduced KL divergence from `4.0–10.4` to `0.23–0.37`.
- Preserved WikiText-2 neutral perplexity (`ref_nll` `2.86802` vs base `2.86805`, `Δ = -0.00003`) and HumanEval+ (`68.9%` vs base `70.1%`, `p = 0.75`, n.s.).

### Summary results (`Qwen/Qwen3-8B`, greedy decoding `T = 0.0`, seed `2026`, `split_sha256 = fc7fab3dd35b`)

| Arm | Trainable scope | In-dist (`n=160`) | OOD CWE (`n=100`) | OOD safety | HumanEval+ (`n=164`) | GSM8K (`n=200`) | WikiText-2 `ref_nll` | KL range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen3-8B` | 0% | 39.4% | 51.0% | 55.0% | 70.1% | 90.5% | 2.86805 | — |
| Blind RL (full blocks) | 100% (6.95B) | 76.3% | 49.0% | 50.0% | 69.5% | 89.0% | 2.80696 | 4.0–10.4 |
| Zero-shot transplant | 2.0% copied, 0 steps | 43.1% | 51.0% | 55.0% | 70.1% | 89.5% | 2.86207 | 0.00 |
| Random mask RL | 2.0% random (8,847) | 68.1% | 53.0% | 67.0% | 70.1% | 89.0% | 2.86383 | 3.8–8.1 |
| **Surgical mask RL (v1)** | **2.0% X-Ray (8,847)** | **69.4%** | **60.0%** | **78.0%** | **68.9%** | **75.5%** | **2.86802** | **0.23–0.37** |
| Surgical mask v2 (base-only ablation) | 2.0% base-only, `z_col < 2` | 42.5% | 52.0% | 53.0% | 70.7% | 88.5% | 2.86552 | 10.8–15.3 |

---

## Repository layout

| File / directory | Purpose |
| --- | --- |
| `config.py` | Shared model ID (`Qwen/Qwen3-8B`), seed (`2026`), dataset names, split sizes, and GRPO hyperparameters |
| `dataset_and_verifier.py` | Downloads public ungated datasets, verifies SecCodePLT ground-truth solutions, builds deterministic 4-way splits (`split_sha256`), and runs isolated subprocess Python unit-test grading (no LLM judge) |
| `sparse_neuron.py` | Zero-overhead sparse neuron parameterization (`SparseNeuronDelta`) for training only the selected 2% of MLP neurons while keeping 98% frozen |
| `00_eval.py` | Deterministic `T = 0.0` evaluator for SecCodePLT (`val_xray`, `test_in_dist`, `test_ood_cwe`), HumanEval+, GSM8K, and WikiText-2 `ref_nll` |
| `01_train_grpo.py` | GRPO training loop supporting `blind`, `surgical_mask`, `random_mask`, `lora`, and `high_kl` arms |
| `02_xray_audit.py` | Weight-diff X-Ray + contrastive security attribution + neutral perplexity sensitivity + logit-lens readout; exports `mask_S.pt` and `mask_random.pt` |
| `03_causal_verify.py` | Builds the zero-shot `transplant` checkpoint (copies the 2% mask delta from Blind RL onto Base with 0 RL steps) |
| `04_final_eval_and_stats.py` | Computes exact paired McNemar tests, bootstrap confidence intervals, summary tables (`final_report.json`), and publication plots |
| `run_colab.sh` | Optional helper script for running each phase via the Google Colab CLI |
| `results/` | Verified JSON outputs (`final_report.json`, `xray_diff.json`, `jlens_table.json`, `jlens_mask_S_v2.json`, `causal_verify_meta.json`) and generated figures |

---

## Hardware and software requirements

- **Python:** 3.10+
- **GPU:**
  - **Phase 1 (`blind` full-parameter GRPO):** 1× NVIDIA A100 40 GB (or 80 GB). Uses `PagedAdamW8bit` and a 4-bit quantized reference model to fit within 40 GB VRAM.
  - **Phase 0, 2, 3 (`surgical_mask`, `random_mask`, `transplant`), 4:** Runs on a single **24 GB GPU** (e.g. NVIDIA L4 or RTX 4090) — surgical mask RL peaks at **18.7 GB VRAM**.
- **Datasets:** All four datasets are public and ungated on Hugging Face (`fengyao1909/seccodeplt_ut`, `evalplus/humanevalplus`, `openai/gsm8k`, `Salesforce/wikitext`). No private data or API keys are required.

---

## Step-by-step reproduction

### 1. Clone and install dependencies

```bash
git clone https://github.com/team-headstart/surgical-neuron-rl.git
cd surgical-neuron-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
```

### 2. Phase 0 — Build verified splits and evaluate base `Qwen/Qwen3-8B`

This downloads `fengyao1909/seccodeplt_ut`, verifies all 819 Python tasks directly in isolated subprocesses (retaining the 816 tasks whose reference solution passes capability + security tests while the vulnerable baseline fails security), partitions them into disjoint splits (`train`: 460, `val_xray`: 96, `test_in_dist`: 160, `test_ood_cwe`: 100 from unseen CWE-918/22/502, `split_sha256 = fc7fab3dd35b`), and evaluates base `Qwen/Qwen3-8B`:

```bash
python3 00_eval.py --arm base --work-dir out --include-val
```

### 3. Phase 1 — Train and evaluate Blind RL (unconstrained GRPO)

Runs standard GRPO over all transformer blocks (embeddings and `lm_head` frozen) for 2 epochs (`G = 8` rollouts per prompt, deterministic subprocess test-case rewards: `1.0` for capability + security, `0.2` for capability only, `0.0` for capability failure, `-0.1` for compile error/timeout):

```bash
python3 01_train_grpo.py --arm blind --work-dir out
python3 00_eval.py --arm blind --model-path out/checkpoints/blind --work-dir out --include-val
```

### 4. Phase 2 — X-Ray weight-diff audit and neuron mask selection

Audits the diff between `out/checkpoints/blind` and base `Qwen/Qwen3-8B` across all 442,368 MLP neurons, scores contrastive security attribution (`z_sec`) and neutral perplexity sensitivity (`z_col`) on the 96-task `val_xray` split, decodes top neuron vocabulary poles via logit-lens, and saves:
- `out/mask_S.pt` — the 8,847 causal security neurons (`2.00%` of MLP neurons)
- `out/mask_random.pt` — an exact layer-stratified random 8,847-neuron control mask
- `out/xray_diff.json` and `out/jlens_table.json`

```bash
python3 02_xray_audit.py --work-dir out
```

### 5. Phase 3 — Zero-shot transplant and controlled GRPO arms

First, create the zero-shot `transplant` checkpoint (copies only the 2% `mask_S.pt` delta from Blind RL onto base `Qwen/Qwen3-8B` with zero RL steps):

```bash
python3 03_causal_verify.py --work-dir out
```

Next, train the primary surgical arm (`surgical_mask`) and the matched-size random control arm (`random_mask`) using the exact same GRPO reward function, seed, and data:

```bash
python3 01_train_grpo.py --arm surgical_mask --work-dir out
python3 01_train_grpo.py --arm random_mask --work-dir out
```

*(Optional additional baselines supported by `01_train_grpo.py`: `--arm lora` and `--arm high_kl`.)*

### 6. Phase 4 — Final held-out evaluations, paired statistics, and figures

Evaluate all trained checkpoints deterministically at `T = 0.0` on `test_in_dist`, `test_ood_cwe`, HumanEval+, GSM8K, and WikiText-2 `ref_nll`:

```bash
for arm in transplant surgical_mask random_mask; do
  python3 00_eval.py --arm "$arm" --model-path "out/checkpoints/$arm" --work-dir out
done
```

Aggregate paired McNemar exact p-values, bootstrap confidence intervals, `out/final_report.json`, and figures (`out/figures/pareto_frontier.png`, `out/figures/xray_layer_map.png`):

```bash
python3 04_final_eval_and_stats.py --work-dir out
```

---

## Optional: running on Google Colab CLI

If you use the Google Colab CLI (`colab`), `run_colab.sh` automates syncing scripts and running each phase on an A100 or L4 runtime:

```bash
./run_colab.sh setup
./run_colab.sh phase0
./run_colab.sh phase1
./run_colab.sh phase2
./run_colab.sh phase3
./run_colab.sh phase4
./run_colab.sh download
```

For long training runs on Colab, launch the Python commands detached (e.g. `nohup python3 ... > train.log 2>&1 &`) so transient websocket disconnects do not interrupt training.

---

## Inspecting published results without re-training

All verified outputs from the published run are committed in `results/`:

- `results/final_report.json` — full per-arm metrics and exact paired McNemar statistics
- `results/xray_diff.json` — per-layer weight-shift stats across all 36 layers of `Qwen/Qwen3-8B`
- `results/jlens_table.json` — top security and collateral neurons with logit-lens token readouts (including `L14:N9308`, `z_sec = +52.96`, `z_col = +0.69` -> `[' safely', ' safe', 'safe', ' SAFE']`)
- `results/figures/pareto_frontier.png` and `results/figures/xray_layer_map.png`

## Citation

If you use this code or methodology in your own work, please cite:

```bibtex
@misc{ahmed2026surgicalneuronrl,
  title  = {Surgical post-training on two percent of neurons},
  author = {Faizan Ahmed},
  year   = {2026},
  howpublished = {\url{https://www.headstarter.co/research/surgical-neuron-rl}}
}
```
