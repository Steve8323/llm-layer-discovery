"""Drop-in FlashAttention-compatible PyTorch modules for the LLM-discovered layers.

Every layer here is strictly causal, supports PyTorch `F.scaled_dot_product_attention` (FlashAttention),
and implements either standard RoPE attention or one of the top mechanisms discovered in the 48-try
primitive search (`astra_arch`) and its natural lightweight expansions:

  - `standard`      : Standard multi-head causal softmax attention with RoPE
  - `ncka_exact`    : LLM recursive #1 — Nonlinear Contextual Key Attention:
                      K_t = ReLU(W_k0 x_t + W_k1 x_{t-1})
  - `cka_linear`    : LLM recursive #2 — Linear Contextual Key Attention:
                      K_t = W_k0 x_t + W_k1 x_{t-1}
  - `cka_dw`        : Lightweight 2-tap depthwise contextual key (<0.02% param overhead):
                      K_t = w_0 * (W_k x_t) + w_1 * (W_k x_{t-1})
  - `shift_diagmem` : LLM recursive #3 — Shifted-key attention + O(Td) diagonal fast-weight memory:
                      K_t = shift(W_k x), out = Attn(Q, K, V) + g * RMSNorm(cummean(K * V) * Q)
  - `ncka_diagmem`  : Hybrid combining LLM #1 contextual keys + LLM #3 diagonal side memory
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def causal_shift(x: torch.Tensor) -> torch.Tensor:
    """Shift sequence right by 1 token along dim=1, zero-padding position 0."""
    return F.pad(x[:, :-1], (0, 0, 1, 0))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape [B, H, T, D]."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def precompute_rope(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0):
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(t, inv)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _diag_fast_weight_memory(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """O(T * d) causal diagonal fast-weight side memory from LLM recursive #3:
        m_t = (1 / (t + 1)) * sum_{s <= t} (k_s * v_s)
        y_t = m_t * q_t
    Computed in float32 for numerical stability in bf16 training.
    """
    kv = (k.float() * v.float()).cumsum(dim=1)
    denom = torch.arange(1, k.shape[1] + 1, device=k.device, dtype=torch.float32)[None, :, None]
    mem = (kv / denom) * q.float()
    return F.rms_norm(mem, (mem.shape[-1],)).to(q.dtype)


class StandardAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = apply_rope(self._split(self.wq(x)), cos, sin)
        k = apply_rope(self._split(self.wk(x)), cos, sin)
        v = self._split(self.wv(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, n, self.dim))


class NonlinearContextualKeyAttention(nn.Module):
    """Exact LLM recursive #1 (`Nonlinear contextual keys`, discovered in 48 tries):
        K_t = ReLU(W_k0 x_t + W_k1 x_{t-1})
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk0 = nn.Linear(dim, dim, bias=False)
        self.wk1 = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = apply_rope(self._split(self.wq(x)), cos, sin)
        k_ctx = F.relu(self.wk0(x) + self.wk1(causal_shift(x)))
        k = apply_rope(self._split(k_ctx), cos, sin)
        v = self._split(self.wv(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, n, self.dim))


class LinearContextualKeyAttention(nn.Module):
    """Exact LLM recursive #2 (`Convolutional context keys`):
        K_t = W_k0 x_t + W_k1 x_{t-1}
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk0 = nn.Linear(dim, dim, bias=False)
        self.wk1 = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = apply_rope(self._split(self.wq(x)), cos, sin)
        k_ctx = self.wk0(x) + self.wk1(causal_shift(x))
        k = apply_rope(self._split(k_ctx), cos, sin)
        v = self._split(self.wv(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, n, self.dim))


class DepthwiseContextualKeyAttention(nn.Module):
    """Parameter-free (<0.02% overhead) expansion of the LLM's 2-tap contextual key discovery:
        k_raw = W_k x_t
        K_t   = w_0 * k_raw_t + w_1 * k_raw_{t-1}
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.k_w0 = nn.Parameter(torch.ones(dim))
        self.k_w1 = nn.Parameter(torch.zeros(dim))

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = apply_rope(self._split(self.wq(x)), cos, sin)
        k_raw = self.wk(x)
        k_ctx = self.k_w0 * k_raw + self.k_w1 * causal_shift(k_raw)
        k = apply_rope(self._split(k_ctx), cos, sin)
        v = self._split(self.wv(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(b, n, self.dim))


class ShiftedDiagMemAttention(nn.Module):
    """Exact LLM recursive #3 (`Shifted attention with diagonal side memory`), modernized for RoPE + SDPA:
        K_t   = shift(W_k x)
        attn  = SoftmaxAttn(RoPE(Q), RoPE(K), V)
        side  = RMSNorm(cummean(K * V) * Q)
        out   = W_o(attn + g * side)
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.mem_gate = nn.Parameter(torch.full((dim,), 0.1))

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q_raw = self.wq(x)
        k_raw = causal_shift(self.wk(x))
        v_raw = self.wv(x)
        q = apply_rope(self._split(q_raw), cos, sin)
        k = apply_rope(self._split(k_raw), cos, sin)
        v = self._split(v_raw)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, self.dim)
        side = _diag_fast_weight_memory(q_raw, k_raw, v_raw)
        return self.wo(y + self.mem_gate * side)


class ContextualKeyDiagMemAttention(nn.Module):
    """Expansion hybrid combining LLM #1's contextual key with LLM #3's diagonal fast-weight memory:
        K_t   = W_k0 x_t + W_k1 x_{t-1}
        attn  = SoftmaxAttn(RoPE(Q), RoPE(K), V)
        side  = RMSNorm(cummean(K * V) * Q)
        out   = W_o(attn + g * side)
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk0 = nn.Linear(dim, dim, bias=False)
        self.wk1 = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.mem_gate = nn.Parameter(torch.full((dim,), 0.1))

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q_raw = self.wq(x)
        k_raw = self.wk0(x) + self.wk1(causal_shift(x))
        v_raw = self.wv(x)
        q = apply_rope(self._split(q_raw), cos, sin)
        k = apply_rope(self._split(k_raw), cos, sin)
        v = self._split(v_raw)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, self.dim)
        side = _diag_fast_weight_memory(q_raw, k_raw, v_raw)
        return self.wo(y + self.mem_gate * side)


LAYER_REGISTRY = {
    "standard": StandardAttention,
    "ncka_exact": NonlinearContextualKeyAttention,
    "cka_linear": LinearContextualKeyAttention,
    "cka_dw": DepthwiseContextualKeyAttention,
    "shift_diagmem": ShiftedDiagMemAttention,
    "ncka_diagmem": ContextualKeyDiagMemAttention,
}
