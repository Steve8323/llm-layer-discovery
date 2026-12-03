# Twitter / X Announcement Kit

**Attach image:** `img/twitter_hero.png` (3408 × 1872 px, 16:9 widescreen, Leaf Labs dark theme)

---

## Option 1 — Main Launch Post (Punchy, High-Signal, Ready to Post)

An LLM invented a better attention layer in 48 tries — beating 960 tries of RL, 960 tries of random search, and standard attention.

We just replicated it, expanded it into a modern RoPE + SwiGLU + FlashAttention Transformer, and open-sourced everything (MIT).

What it actually built from 15 basic ops:
`K[t] = ReLU(W_k0 @ x[t] + W_k1 @ x[t-1])` (and a linear 2-tap variant + an O(Td) diagonal fast-weight side memory).

Results (strictly ≤ standard attention's parameter count):
• **20× fewer search tries** than RL & random search (48 vs 960)
• **2.18× lower loss** at 10M params (6L, 3 seeds)
• **1.43× fewer tokens** & **−14.2% perplexity** (69.0 vs 80.4 PPL) on pure GPT-2 BPE language modeling (6L RoPE + SwiGLU + SDPA)
• **96.8% vs 7.9%** associative recall in 6L RoPE GPT

Blog post (with every ablation + our honest 100M depth caveat): https://leaflabs.ai/blog/llm-layer-discovery
Code, all 2,022 search traces, & drop-in PyTorch layers: https://github.com/Steve8323/llm-layer-discovery

---

## Option 2 — Tight Short Tweet (Under 280 chars)

An LLM synthesized a better attention layer from 15 basic ops in 48 tries — 20× faster than RL & random search.

Dropped into a modern 6L RoPE + SwiGLU + FlashAttention GPT (fewer params): **1.43× faster** & **−14.2% PPL** on real BPE text.

Open-sourced (MIT): https://github.com/Steve8323/llm-layer-discovery

---

## Optional Follow-Up Thread (Replies 2–4)

**2/4 · Why does it work?**
Standard attention computes `K[t] = W_k @ x[t]` from a single token, so induction heads must burn an entire earlier layer just to shift `x[t-1]` into position `t`.

The LLM discovered full cross-channel 2-tap contextual keys (`W_k0 x[t] + W_k1 x[t-1]`) — giving every layer native bigram/transition keys at full FlashAttention speed.

A depthwise-only shift ablation (`w0*k[t] + w1*k[t-1]`) tied standard attention (80.6 vs 80.4 PPL), proving the cross-channel matrix `W_k1` is doing the real work.

**3/4 · The Round-4 ReLU ablation & Diagonal Side Memory**
• Adding `ReLU` (`LLM #1`) creates sparse conjunction gates: on 6L RoPE+SwiGLU multi-task, it crosses the recall phase transition to **96.8%** (and **42.0%** on 2× harder 48-pair OOD recall) while standard RoPE attention and linear contextual keys stay at chance (~7.5%).
• `LLM #3` pairs shifted keys with an O(Td) diagonal fast-weight memory `cummean(K * V) * Q` — hitting **1.38× faster** BPE LM (−11.7% PPL) with zero extra projection matrices.

**4/4 · Full honesty on prior art & scaling**
We aren't claiming alien math — these cleanly recombine induction-head shifts (Olsson et al.), Primer-style causal key convs, and Ba et al. fast weights.

And we included our honest 100M FineWeb-Edu lesson too: shallow 2-layer search exaggerates inductive shortcuts, which narrow at 8 layers (1.087 vs 1.100 at 100M, 13% faster/step).

All 2,022 traces, unit/causality tests, local replication scripts, and Modal H100 64M FineWeb-10B runners are in the MIT repo:
https://github.com/Steve8323/llm-layer-discovery
