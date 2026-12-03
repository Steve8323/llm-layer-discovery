"""Scaffold-free 24-instruction typed primitive engine (exact `astra_blind` follow-up).

No fixed residual connection, normalization, positional embedding, or FFN scaffold is given:
every block must construct its entire transformation from the 15 elementary operations.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

OPS = [
    "lin", "add", "mul", "exp", "relu", "norm", "cummean", "score",
    "apply", "hardmax", "sub", "square", "sigmoid", "shift", "decay",
]
UNARY = {
    "lin", "exp", "relu", "norm", "cummean", "hardmax",
    "square", "sigmoid", "shift", "decay",
}
L = 24


def out_type(op: str, ta: str) -> str:
    if op in {"lin", "cummean", "apply", "shift", "decay"}:
        return "T"
    if op in {"score", "hardmax"}:
        return "P"
    return ta


def arg_a_ok(op: str, t: str, last: bool = False) -> bool:
    if op in {"lin", "cummean", "score", "shift", "decay"} and t != "T":
        return False
    if op in {"apply", "hardmax"} and t != "P":
        return False
    return not last or out_type(op, t) == "T"


def arg_b_ok(op: str, ta: str, tb: str) -> bool:
    if op in {"add", "mul", "sub"}:
        return ta == tb
    if op in {"score", "apply"}:
        return tb == "T"
    return False


def validate(program) -> list[str]:
    if not isinstance(program, (list, tuple)) or not 1 <= len(program) <= L:
        raise ValueError(f"program must have 1..{L} instructions")
    types = ["T"]
    for i, item in enumerate(program):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"instruction {i}: expected triple")
        op, a, b = item
        if op not in OPS or type(a) is not int or type(b) is not int:
            raise ValueError(f"instruction {i}: invalid op/index")
        if not 0 <= a < len(types) or not arg_a_ok(op, types[a]):
            raise ValueError(f"instruction {i}: invalid first argument")
        if op in UNARY:
            if b != -1:
                raise ValueError(f"instruction {i}: unary second argument must be -1")
        elif not 0 <= b < len(types) or not arg_b_ok(op, types[a], types[b]):
            raise ValueError(f"instruction {i}: invalid second argument")
        types.append(out_type(op, types[a]))
    if types[-1] != "T":
        raise ValueError("final register must be T")
    return types


def canonical(program) -> list[tuple[str, int, int]]:
    validate(program)
    needed = {len(program)}
    for idx in range(len(program), 0, -1):
        if idx in needed:
            _, a, b = program[idx - 1]
            needed.add(a)
            if b >= 0:
                needed.add(b)
    mapping = {0: 0}
    result = []
    for idx, (op, a, b) in enumerate(program, 1):
        if idx in needed:
            result.append((op, mapping[a], mapping[b] if b >= 0 else -1))
            mapping[idx] = len(result)
    return result


def parameter_formula(width: int, layers: int, nlin: int, vocab: int) -> int:
    return layers * nlin * (width * width + width) + 2 * vocab * width + vocab


class ScaffoldFreeBlock(nn.Module):
    def __init__(self, program, width: int, heads: int, max_seq: int):
        super().__init__()
        self.program = program
        self.types = validate(program)
        self.width = width
        self.heads = heads
        self.lins = nn.ModuleDict(
            {str(i): nn.Linear(width, width) for i, (op, _, _) in enumerate(program) if op == "lin"}
        )
        idx = torch.arange(max_seq)
        delta = idx[:, None] - idx[None, :]
        self.register_buffer("causal", delta >= 0, persistent=False)
        self.register_buffer("decay_matrix", (0.9 ** delta.clamp_min(0)) * (delta >= 0), persistent=False)

    def heads_view(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        return x.reshape(b, t, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        mask = self.causal[:n, :n]
        r = [x]
        for i, (op, a, b) in enumerate(self.program):
            A = r[a]
            B = r[b] if b >= 0 else None
            is_p = self.types[a] == "P"
            if op == "lin":
                z = self.lins[str(i)](A)
            elif op == "add":
                z = A + B
            elif op == "sub":
                z = A - B
            elif op == "mul":
                z = A * B
            elif op == "square":
                z = A.square()
            elif op == "sigmoid":
                z = A.sigmoid()
            elif op == "relu":
                z = F.relu(A)
            elif op == "exp":
                z = A.clamp(-10, 10).exp()
            elif op == "norm":
                z = A / (A.abs().sum(-1, keepdim=True) + 1e-6) if is_p else F.layer_norm(A, (self.width,))
            elif op == "cummean":
                z = A.cumsum(1) / torch.arange(1, n + 1, device=A.device, dtype=A.dtype)[None, :, None]
            elif op == "shift":
                z = F.pad(A[:, :-1], (0, 0, 1, 0))
            elif op == "decay":
                z = self.decay_matrix[:n, :n].to(A.dtype) @ A
            elif op == "score":
                z = self.heads_view(A) @ self.heads_view(B).transpose(-1, -2) / math.sqrt(self.width / self.heads)
            elif op == "apply":
                z = (A @ self.heads_view(B)).transpose(1, 2).reshape(x.shape)
            elif op == "hardmax":
                hard = F.one_hot(A.masked_fill(~mask, float("-inf")).argmax(-1), n).to(A.dtype)
                z = hard + A - A.detach()
            else:
                raise AssertionError(op)
            if self.types[i + 1] == "P":
                z = z.masked_fill(~mask, 0)
            r.append(z)
        return r[-1]


class ScaffoldFreeModel(nn.Module):
    def __init__(self, program, heads: int = 4, budget: int = 100000, layers: int = 2, vocab: int = 256, max_seq: int = 512):
        super().__init__()
        self.program = canonical(program)
        self.heads = heads
        self.max_seq = max_seq
        nlin = sum(op == "lin" for op, _, _ in self.program)
        width = 4
        while parameter_formula(width + 4, layers, nlin, vocab) <= budget:
            width += 4
        self.width = width
        self.emb = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([ScaffoldFreeBlock(self.program, width, heads, max_seq) for _ in range(layers)])
        self.out = nn.Linear(width, vocab)
        self.nparams = sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


def blind_discovered_programs() -> dict[str, dict]:
    """Selected winners from the scaffold-free, task-blind discovery run (`astra_blind`)."""
    n31 = [
        ["norm", 0, -1], ["lin", 1, -1], ["shift", 1, -1], ["lin", 3, -1],
        ["score", 2, 4], ["exp", 5, -1], ["norm", 6, -1], ["lin", 1, -1],
        ["apply", 7, 8], ["lin", 9, -1], ["add", 0, 10], ["lin", 11, -1],
        ["sigmoid", 12, -1], ["decay", 8, -1], ["lin", 14, -1], ["mul", 13, 15],
        ["add", 11, 16], ["norm", 17, -1],
    ]
    s05 = [
        ["norm", 0, -1], ["lin", 1, -1], ["lin", 1, -1], ["shift", 3, -1],
        ["score", 2, 4], ["exp", 5, -1], ["norm", 6, -1], ["lin", 1, -1],
        ["apply", 7, 8], ["lin", 1, -1], ["sigmoid", 10, -1], ["mul", 11, 8],
        ["decay", 12, -1], ["cummean", 12, -1], ["lin", 14, -1], ["add", 13, 15],
        ["lin", 16, -1], ["sigmoid", 17, -1], ["mul", 9, 18], ["add", 19, 16],
        ["lin", 20, -1], ["add", 0, 21], ["norm", 22, -1],
    ]
    transformer_ref = [
        ["norm", 0, -1], ["lin", 1, -1], ["lin", 1, -1], ["lin", 1, -1],
        ["score", 2, 3], ["exp", 5, -1], ["norm", 6, -1], ["apply", 7, 4],
        ["lin", 8, -1], ["add", 0, 9], ["norm", 10, -1], ["lin", 11, -1],
        ["relu", 12, -1], ["lin", 13, -1], ["lin", 11, -1], ["relu", 15, -1],
        ["lin", 16, -1], ["add", 14, 17], ["add", 10, 18],
    ]
    return {
        "n31": {"name": "n31 (Blind zero-shot #1, post-LN)", "heads": 4, "program": n31},
        "n31_preln": {"name": "n31_preln (Blind zero-shot #1, pre-LN fix)", "heads": 4, "program": n31[:-1]},
        "s05": {"name": "s05 (Blind recursive #1, post-LN)", "heads": 4, "program": s05},
        "s05_preln": {"name": "s05_preln (Blind recursive #1, pre-LN fix)", "heads": 4, "program": s05[:-1]},
        "transformer_ref": {"name": "Transformer reference (in primitives)", "heads": 4, "program": transformer_ref},
    }
