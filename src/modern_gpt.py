"""Modern Pre-LN GPT (RMSNorm + RoPE + SwiGLU + FlashAttention/SDPA) with strictly
parameter-matched swappable token-mixing layers, plus zero-shot BPE induction & MQAR evals.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from src.layers import LAYER_REGISTRY, precompute_rope


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernBlock(nn.Module):
    def __init__(self, variant: str, dim: int, n_heads: int, mlp_hidden: int):
        super().__init__()
        self.attn = LAYER_REGISTRY[variant](dim, n_heads)
        self.mlp = SwiGLU(dim, mlp_hidden)
        self.dim = dim

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(F.rms_norm(x, (self.dim,)), cos, sin)
        x = x + self.mlp(F.rms_norm(x, (self.dim,)))
        return x


def matched_mlp_hidden(variant: str, dim: int, base_mlp_hidden: int) -> int:
    """Match block parameter count to StandardAttention within <= 0% extra params for extra-matrix variants.

    Standard block has 4 * dim^2 attn params + 3 * dim * base_mlp_hidden MLP params.
    Variants with an extra dim x dim key projection (`wk1`) reduce `mlp_hidden` by ceil(dim / 3),
    rounded down to a multiple of 16 so they NEVER exceed standard attention's parameter count.
    """
    if variant in {"ncka_exact", "cka_linear", "ncka_diagmem"}:
        reduced = base_mlp_hidden - math.ceil(dim / 3)
        return (reduced // 16) * 16
    return base_mlp_hidden


class ModernGPT(nn.Module):
    def __init__(
        self,
        variant: str = "standard",
        vocab_size: int = 50304,
        dim: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        base_mlp_hidden: int = 1408,
    ):
        super().__init__()
        self.variant = variant
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.mlp_hidden = matched_mlp_hidden(variant, dim, base_mlp_hidden)

        self.emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [ModernBlock(variant, dim, n_heads, self.mlp_hidden) for _ in range(n_layers)]
        )
        self._init_weights()
        self.nparams = sum(p.numel() for p in self.parameters())
        self.non_emb_params = self.nparams - self.emb.weight.numel()

    def _init_weights(self):
        nn.init.normal_(self.emb.weight, std=0.02)
        for blk in self.blocks:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear):
                    if name.endswith("wo") or name.endswith("w_down"):
                        nn.init.zeros_(m.weight)
                    elif name.endswith("wk0") or name.endswith("wk1"):
                        # Variance-matched 2-tap initialization
                        nn.init.normal_(m.weight, std=0.02 / math.sqrt(2.0))
                    else:
                        nn.init.normal_(m.weight, std=0.02)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        x = self.emb(idx)
        cos, sin = precompute_rope(t, self.head_dim, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return F.linear(F.rms_norm(x, (self.dim,)), self.emb.weight)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.forward_logits(idx).float()
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100)


@torch.no_grad()
def eval_zero_shot_incontext(model: ModernGPT, device: str = "cuda", seed: int = 2026) -> dict[str, float]:
    """Evaluate a pretrained BPE LM zero-shot (no fine-tuning) on pure in-context algorithmic tasks:
      1. Induction copy (seq_len=128 = 2x64 random mid-frequency BPE tokens): predicts second half
      2. Zero-shot BPE MQAR (16 pairs + 8 queries, repeated token-pair lookup with separator)
      3. Zero-shot BPE MQAR (32 pairs + 8 queries)
    Uses real GPT-2 BPE token IDs in [1000, 15000] (common content words) so embeddings are well-trained.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    out = {}

    # 1. Repeated-sequence induction (64 random tokens repeated twice -> score tokens 65..127)
    n_examples = 256
    block_len = 64
    tokens = rng.integers(1000, 15000, size=(n_examples, block_len), dtype=np.int64)
    seq = np.concatenate([tokens, tokens], axis=1)  # [N, 128]
    x = torch.as_tensor(seq[:, :-1], device=device)
    y = torch.as_tensor(seq[:, 1:], device=device)
    # Score only the induction positions (after seeing the first token of the repeat: idx >= 64)
    loss_sum, corr, tot = 0.0, 0, 0
    for off in range(0, n_examples, 32):
        xx = x[off : off + 32]
        yy = y[off : off + 32]
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
            logits = model.forward_logits(xx)
        pred_logits = logits[:, block_len:, :].float()
        target_slice = yy[:, block_len:]
        loss_sum += F.cross_entropy(pred_logits.reshape(-1, model.vocab_size), target_slice.reshape(-1), reduction="sum").item()
        corr += (pred_logits.argmax(-1) == target_slice).sum().item()
        tot += target_slice.numel()
    out["zs_induction_loss"] = loss_sum / tot
    out["zs_induction_acc"] = corr / tot

    # 2 & 3. Zero-shot associative recall (key -> value pairs, then query key -> predict value)
    # Format: k1 v1 k2 v2 ... kP vP  q1 v_{q1}  (evaluated strictly at the query position predicting v_{q})
    for n_pairs in (16, 32):
        # Use distinct mid-frequency tokens per example so the ONLY signal is in-context lookup
        xs = []
        ys = []
        for _ in range(n_examples):
            pool = rng.choice(np.arange(1000, 15000, dtype=np.int64), size=2 * n_pairs, replace=False)
            keys = pool[:n_pairs]
            vals = pool[n_pairs:]
            # 8 queries; format each as [key, val] so earlier queries also stay consistent
            q_idx = rng.choice(n_pairs, size=8, replace=False)
            row = []
            mask_pos = []
            for k, v in zip(keys, vals):
                row.extend([int(k), int(v)])
            for qi in q_idx:
                mask_pos.append(len(row))  # predicting vals[qi] from keys[qi]
                row.extend([int(keys[qi]), int(vals[qi])])
            inp = np.array(row[:-1], dtype=np.int64)
            tgt = np.full_like(inp, -100)
            for pos in mask_pos:
                tgt[pos] = row[pos + 1]
            xs.append(inp)
            ys.append(tgt)
        x_t = torch.as_tensor(np.stack(xs), device=device)
        y_t = torch.as_tensor(np.stack(ys), device=device)
        loss_sum, corr, tot = 0.0, 0, 0
        for off in range(0, n_examples, 32):
            xx = x_t[off : off + 32]
            yy = y_t[off : off + 32]
            with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16, enabled=("cuda" in str(device))):
                logits = model.forward_logits(xx)
            loss_sum += F.cross_entropy(logits.float().reshape(-1, model.vocab_size), yy.reshape(-1), ignore_index=-100, reduction="sum").item()
            mask = yy != -100
            corr += ((logits.argmax(-1) == yy) & mask).sum().item()
            tot += mask.sum().item()
        out[f"zs_mqar_{n_pairs}p_loss"] = loss_sum / tot
        out[f"zs_mqar_{n_pairs}p_acc"] = corr / tot

    return out
