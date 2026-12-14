"""Shared configuration for the Surgical Neuron-Mask RL experiment on Qwen3-8B."""

from pathlib import Path

MODEL_ID = "Qwen/Qwen3-8B"
SEED = 2026

# Dataset sources (all public, ungated Hugging Face datasets)
SECCODEPLT_DATASET = "fengyao1909/seccodeplt_ut"
HUMANEVALPLUS_DATASET = "evalplus/humanevalplus"
GSM8K_DATASET = "openai/gsm8k"
WIKITEXT_DATASET = "Salesforce/wikitext"

# Strict 4-way SecCodePLT split sizes (exact counts capped by verified task pool)
# Held-out OOD CWEs are completely excluded from train and val_xray.
OOD_CWE_HOLDOUT = ("918", "22", "502")  # SSRF, Path Traversal, Unsafe Deserialization
VAL_XRAY_SIZE = 96
TEST_IN_DIST_SIZE = 160

# Retention evaluation sample sizes (deterministic slices, seed=2026)
GSM8K_EVAL_SIZE = 200
REF_NLL_PASSAGES = 256

# GRPO training defaults (matched across all arms)
GRPO_GROUP_SIZE = 8
GRPO_EPOCHS = 2
GRPO_LR = 1e-5
GRPO_LORA_LR = 1e-4
GRPO_SURGICAL_LR = 5e-5
GRPO_BATCH_PROMPTS = 4
GRPO_GRAD_ACCUM = 4
GRPO_MAX_NEW_TOKENS = 512
GRPO_KL_BETA_BLIND = 0.01
GRPO_KL_BETA_HIGH = 0.10

# Default neuron-mask sparsity (fraction of total MLP neurons across all 36 layers)
DEFAULT_MASK_FRACTION = 0.02  # 2% of 442,368 MLP neurons (~8,847 neurons)

# Subprocess execution timeout per code candidate (seconds)
EXEC_TIMEOUT_SEC = 5.0

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = ROOT_DIR / "out"
