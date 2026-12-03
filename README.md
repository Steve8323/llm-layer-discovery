# An LLM Invented a Better Attention Layer in 48 Tries

[![License: MIT](https://img.shields.io/badge/License-MIT-3FAE74.svg)](LICENSE)

> **20× fewer search tries than RL & random search · 2.18× lower loss at 10M (6L) · 1.43× faster on real GPT-2 BPE language modeling (−14.2% perplexity) — strictly equal or fewer parameters, drop-in FlashAttention/SDPA compatible.**

![An LLM Invented a Better Attention Layer in 48 Tries](img/twitter_hero.png)

## Overview

Can a large language model construct neural network sequence layers directly from elementary arithmetic primitives — faster than reinforcement learning and random search, and stronger than standard self-attention?

This repository open-sources the complete experimental engine, all **2,022 evaluated search traces**, every LLM proposer prompt and JSON output, an **independent 32-run local replication**, the full **100K → 10M → 100M scaling & depth diagnostics**, and **drop-in modern RoPE + RMSNorm + SwiGLU + FlashAttention/SDPA PyTorch modules** evaluated on real GPT-2 BPE language modeling and multi-task associative recall.

## Headline Results

### 1. Search Efficiency from 15 Elementary Primitives (`astra_arch`, 100K params, 2 layers)

Given a typed 12-instruction register DSL (`lin`, `add`, `sub`, `mul`, `square`, `relu`, `sigmoid`, `exp`, `norm`, `shift`, `cummean`, `decay`, `score`, `apply`, `hardmax`), an isolated LLM proposer (0 tool calls, 0 web access) beat both **960 tries of GRU REINFORCE RL / random search** and **hand-written 4-head softmax attention** in **48 tries**:

| Method / Discovered Layer | Search Tries | Orig. Val (L40S) | Orig. 3-Seed Test (L40S) | Independent Local Rep. (M4 CPU) | Recall Acc (Rep.) |
|---|---:|---:|---:|---:|---:|
| **LLM Recursive #3 · `shift_diagmem`** | **48** | 0.3287 | **0.3452 ± 0.0071** | **0.3460 ± 0.0152** | **99.6%** |
| **LLM Zero-Shot #1 · `prev_key_curr_val`** | **48** | 0.3846 | 0.4323 ± 0.0262 | 0.4024 ± 0.0150 | **99.9%** |
| **LLM Recursive #2 · `cka_linear`** | **48** | 0.3221 | 0.3954 ± 0.0813 | 0.4085 ± 0.1059 | 69.3% |
| **LLM Recursive #1 · `ncka` (ReLU)** | **48** | **0.3025** | 0.4308 ± 0.0714 | 0.4396 ± 0.0991 | 55.7% |
| Standard Attention (`standard_softmax_4h`, QKVO) | hand | 0.5562 | 0.5650 ± 0.0104 | 0.5548 ± 0.0048 | 8.0% |
| Random Search #1 (`random_0617`) | 960 | 0.6125 | 0.6168 ± 0.0144 | 0.6124 ± 0.0059 | 12.2% |
| GRU REINFORCE RL #1 (`rl_0002`) | 960 | 0.6160 | 0.6457 ± 0.0245 | 0.6337 ± 0.0012 | 7.5% |

- **10M Scale (6 layers, NVIDIA L40S, width-scaled LR `3e-4`, 3 seeds 404/505/606):** `ncka` reaches **`0.2044 ± 0.0532`** (byte LM **`2.010`**, recall loss **`0.0009`**) vs. Standard Q/K/V/O 4-head attention **`0.4465 ± 0.0026`** (byte LM **`2.176`**, recall **`2.593`**) — **2.18× lower composite loss**.
- **Scaffold-Free Task-Blind Follow-Up (`astra_blind`):** With NO residual, NO normalization, NO MLP, NO positional embeddings, and unlabeled byte streams A–D, the LLM constructed complete residual attention-plus-EMA blocks in 48 tries (`0.3514` recursive, `0.3931` zero-shot vs. `0.7520` transformer-in-primitives, `0.7699` random-240, `0.8456` RL-48).

### 2. Modern 6-Layer RoPE + SwiGLU + FlashAttention/SDPA Expansion

Dropping the exact top-3 LLM-discovered mechanisms into a modern Pre-LN GPT (`RMSNorm` + `RoPE` + `SwiGLU` + `F.scaled_dot_product_attention`) with **strictly equal or fewer parameters** (`mlp_hidden` reduced from `512` to `448` for extra-matrix key variants):

#### Pure GPT-2 BPE Language Modeling (CodeParrot Python + MetaMathQA, 12.31M params, 6L, zero synthetic tasks)

| Variant | Params | Avg Val Loss ↓ | Avg PPL ↓ | Python (256) | Math (256) | Python 2× (512) | Tokens-to-Target Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cka_linear`** (LLM #2) | **12.31M** | **4.2339** | **68.98 (−14.2%)** | **3.6452** | **4.8225** | **3.6518** | **1.43×** |
| **`shift_diagmem`** (LLM #3) | 12.31M | **4.2617** | **70.93 (−11.7%)** | 3.6489 | 4.8745 | 3.6637 | **1.38×** |
| **`ncka_exact`** (LLM #1) | **12.31M** | **4.2740** | **71.81 (−10.6%)** | 3.6919 | 4.8561 | 3.7117 | **1.33×** |
| `standard` (RoPE + SDPA) | 12.31M | 4.3866 | 80.36 (base) | 3.8192 | 4.9539 | 3.8439 | 1.00× |
| `cka_dw` (depthwise shift only) | 12.31M | 4.3896 | 80.61 (+0.3%) | 3.8043 | 4.9749 | 3.8178 | — |

#### Modern 6-Layer Multi-Task + Associative Recall + Hard 48-Pair OOD (2.70M params, 6L, 2 seeds 404/505)

| Variant | Params | 4-Task Comp ↓ | Byte LM ↓ | 2× Byte LM ↓ | Recall (s404) | Hard 48-Pair (s404) | Count (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ncka_exact`** (LLM #1, ReLU) | **2.70M** | **0.5399** | 2.159 | 2.248 | **96.8%** | **42.0%** | **41.5%** |
| **`shift_diagmem`** (LLM #3) | 2.70M | 0.6667 | **2.142** | 2.270 | **96.9%** | 26.5% | 15.7% |
| `cka_dw` (depthwise shift) | 2.71M | 0.6596 | 2.205 | 2.269 | 9.9% | 8.1% | 29.6% |
| `standard` (RoPE + SDPA) | 2.70M | 0.7145 | 2.242 | 2.297 | 7.9% | 6.9% | 20.4% |
| `cka_linear` (no ReLU) | **2.70M** | 0.7261 | 2.253 | 2.325 | 7.5% | 6.5% | 26.9% |

## The Discovered Mechanisms (Drop-in PyTorch)

```python
from src.layers import (
    StandardAttention,
    NonlinearContextualKeyAttention,  # LLM #1: K_t = ReLU(W_k0 x_t + W_k1 x_{t-1})
    LinearContextualKeyAttention,     # LLM #2: K_t = W_k0 x_t + W_k1 x_{t-1}
    ShiftedDiagMemAttention,          # LLM #3: K_t = shift(W_k x) + g * RMSNorm(cummean(K * V) * Q)
)
```

![Inside the discovered layers](img/layer-architecture.png)

## Scientific Honesty, Prior Art, and Caveats

- **Prior art:** The discovered layers cleanly recombine well-known building blocks rather than claiming alien mathematics: explicit shifted-key induction circuits (Olsson et al., 2022), causal temporal key convolutions (Primer, So et al., 2021), diagonal fast-weight memory (Ba et al., 2016), and LLM-guided architecture search (EvoPrompting, GENIUS, FunSearch, AlphaEvolve).
- **100M depth lesson:** In our earlier scaffold-free FineWeb-Edu scaling run (`astra_scale100m`), removing the 2-layer bottleneck (jumping from 2 layers to 8 layers at 10M and 100M) dramatically narrowed the gap between the MLP-free blind winner `n31` and a transformer reference (`1.0874` vs. `1.1002` at 100M on H100, with `n31` running 13% faster/step). Always benchmark at fair depth!
- **BPE scale scope:** Our pure GPT-2 BPE results above are measured at 6 layers / 12.31M parameters (single seed, 2.87M fresh tokens on Apple M4 MPS). Detached Modal H100 scripts (`experiments/expand_modern_gpt.py`, `experiments/expand_multitask_l8.py`) are included so you can scale the exact same parameter-matched comparison to 64M–124M parameters on FineWeb-10B.

## Quickstart & Replication

```bash
git clone https://github.com/Steve8323/llm-layer-discovery.git
cd llm-layer-discovery
pip install -r requirements.txt

# 1. Verify causality, type safety, corpus SHA-256, and strict parameter matching
PYTHONPATH=. pytest -v

# 2. Fast 15-second local smoke test
PYTHONPATH=. python -m experiments.replicate_local --quick

# 3. Full 32-run local CPU replication of the 48-try proxy benchmark (8 models x 4 seeds)
PYTHONPATH=. python -m experiments.run_proxy_replication

# 4. Modern 6-layer RoPE + SwiGLU + SDPA multi-task & 2x/4x extrapolation expansion (CUDA/MPS/CPU)
PYTHONPATH=. python -m experiments.expand_modern_multitask --seeds 404 505 --steps 1200

# 5. Regenerate every chart in img/ directly from saved JSON measurements
python scripts/make_figures.py

# 6. Scale to 12-layer 64M FineWeb-10B BPE on Modal H100s
modal run --detach experiments/expand_modern_gpt.py
```

## Repository Structure

```
├── src/
│   ├── engine.py            # 15-primitive typed DSL + GRU REINFORCE controller + baselines
│   ├── harness.py           # Fixed 4-task benchmark (TinyShakespeare byte LM + Recall + Copy + Count)
│   ├── blind_engine.py      # Scaffold-free 24-op DSL (astra_blind follow-up)
│   ├── layers.py            # Drop-in FlashAttention/SDPA PyTorch modules (NCKA, CKA, Shift+DiagMem)
│   └── modern_gpt.py        # Strictly param-matched RoPE + RMSNorm + SwiGLU GPT + zero-shot BPE evals
├── data/
│   ├── input.txt            # TinyShakespeare corpus (SHA-256: 86c4e6aa...c565ed)
│   ├── astra_arch_traces.json   # All 2,022 evaluated search records (48 LLM vs 960 RL / 960 Random)
│   ├── astra_blind_traces.json  # All 384 scaffold-free task-blind search records
│   └── proposals/           # Exact zero-shot & recursive LLM proposer prompts and outputs
├── experiments/             # Local CPU/MPS replication + detached Modal H100/L40S scaling runners
├── results/                 # All saved JSON measurement logs (local + verified historical NVIDIA runs)
├── scripts/make_figures.py  # Reproducible 240-DPI figure generator
├── img/                     # Generated Twitter hero card & blog figures
└── tests/                   # Causality, split-isolation, and parameter-matching unit tests
```

## License

MIT License — Leaf Labs (Steven Hou), 2026.
