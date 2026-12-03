"""Typed primitive architecture search engine (15 elementary tensor operations).

T registers have shape [batch, time, width]; P registers have shape [batch, heads, time, time].
All pairwise (P) registers are causally masked after every instruction, including elementwise ops.
`decay` is a fixed 0.9 scalar causal scan, not a learned state-space model.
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
L = 12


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


def op_ok(op: str, types: list[str], last: bool = False) -> bool:
    return any(
        arg_a_ok(op, t, last)
        and (op in UNARY or any(arg_b_ok(op, t, b) for b in types))
        for t in types
    )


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
    """Eliminate dead instructions and renumber live registers densely."""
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_formula(width: int, layers: int, nlin: int, vocab: int, max_seq: int, use_pos: bool = True) -> int:
    pos_terms = max_seq if use_pos else 0
    return layers * ((4 + nlin) * width * width + (7 + nlin) * width) + (2 * vocab + pos_terms + 2) * width + vocab


class PrimitiveBlock(nn.Module):
    def __init__(self, program, width: int, heads: int, max_seq: int):
        super().__init__()
        self.program = program
        self.types = validate(program)
        self.width = width
        self.heads = heads
        self.lins = nn.ModuleDict(
            {str(i): nn.Linear(width, width) for i, (op, _, _) in enumerate(program) if op == "lin"}
        )
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width))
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
        r = [self.norm1(x)]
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
                if is_p:
                    am = A.masked_fill(~mask, float("-inf"))
                    z = (am - am.amax(-1, keepdim=True)).exp()
                else:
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
        x = x + r[-1]
        return x + self.ff(self.norm2(x))


class Model(nn.Module):
    def __init__(self, program, heads: int = 1, budget: int = 100000, layers: int = 2, vocab: int = 256, max_seq: int = 256, use_pos: bool = True):
        super().__init__()
        if heads not in (1, 4):
            raise ValueError("heads must be 1 or 4")
        if layers < 1:
            raise ValueError("layers must be positive")
        self.program = canonical(program)
        self.heads = heads
        self.max_seq = max_seq
        self.use_pos = use_pos
        nlin = sum(op == "lin" for op, _, _ in self.program)
        width = 4
        while parameter_formula(width + 4, layers, nlin, vocab, max_seq, use_pos=use_pos) <= budget:
            width += 4
        if parameter_formula(width, layers, nlin, vocab, max_seq, use_pos=use_pos) > budget:
            raise ValueError("budget too small")
        self.width = width
        self.emb = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(max_seq, width) if use_pos else None
        self.blocks = nn.ModuleList([PrimitiveBlock(self.program, width, heads, max_seq) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, vocab)
        self.nparams = count_parameters(self)
        assert self.nparams == parameter_formula(width, layers, nlin, vocab, max_seq, use_pos=use_pos)
        assert self.nparams <= budget

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] > self.max_seq:
            raise ValueError("sequence exceeds max_seq")
        h = self.emb(tokens)
        if self.pos is not None:
            h = h + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h))


class Controller(nn.Module):
    """GRU REINFORCE architecture search controller over the 12-instruction typed DSL."""

    def __init__(self, h: int = 64):
        super().__init__()
        self.cell = nn.GRUCell(h, h)
        self.h0 = nn.Parameter(torch.zeros(1, h))
        self.start = nn.Parameter(torch.zeros(1, h))
        self.op_emb = nn.Embedding(len(OPS), h)
        self.reg_emb = nn.Embedding(L + 1, h)
        self.op_head = nn.Linear(h, len(OPS))
        self.a_head = nn.Linear(h, L + 1)
        self.b_head = nn.Linear(h, L + 1)
        self.heads_head = nn.Linear(h, 2)

    def sample(self, uniform: bool = False):
        h = self.h0
        inp = self.start
        types = ["T"]
        program = []
        lp = 0.0
        ent = 0.0

        def pick(logits, valid):
            nonlocal lp, ent
            m = torch.tensor(valid, device=logits.device, dtype=torch.bool)
            logits = torch.zeros_like(logits) if uniform else logits
            dist = torch.distributions.Categorical(logits=logits.masked_fill(~m, float("-inf")))
            v = dist.sample()
            lp = lp + dist.log_prob(v)
            ent = ent + dist.entropy()
            return v.item()

        heads = (1, 4)[pick(self.heads_head(h)[0], [True, True])]
        for i in range(L):
            last = i == L - 1
            h = self.cell(inp, h)
            op = OPS[pick(self.op_head(h)[0], [op_ok(o, types, last) for o in OPS])]
            h = self.cell(self.op_emb(torch.tensor([OPS.index(op)], device=h.device)), h)
            valid = [
                j < len(types)
                and arg_a_ok(op, types[j], last)
                and (op in UNARY or any(arg_b_ok(op, types[j], tb) for tb in types))
                for j in range(L + 1)
            ]
            a = pick(self.a_head(h)[0], valid)
            b = -1
            if op not in UNARY:
                h = self.cell(self.reg_emb(torch.tensor([a], device=h.device)), h)
                b = pick(self.b_head(h)[0], [j < len(types) and arg_b_ok(op, types[a], types[j]) for j in range(L + 1)])
            program.append((op, a, b))
            types.append(out_type(op, types[a]))
            inp = self.reg_emb(torch.tensor([len(types) - 1], device=h.device))
        validate(program)
        return {"program": program, "heads": heads}, lp, ent


def baselines() -> dict[str, dict]:
    soft_qkv = [("lin", 0, -1), ("lin", 0, -1), ("lin", 0, -1), ("score", 1, 2), ("exp", 4, -1), ("norm", 5, -1), ("apply", 6, 3)]
    soft_qkvo = soft_qkv + [("lin", 7, -1)]
    linear = [("lin", 0, -1), ("lin", 0, -1), ("lin", 0, -1), ("relu", 1, -1), ("relu", 2, -1), ("score", 4, 5), ("norm", 6, -1), ("apply", 7, 3)]
    polynomial = [("lin", 0, -1), ("lin", 0, -1), ("lin", 0, -1), ("score", 1, 2), ("square", 4, -1), ("norm", 5, -1), ("apply", 6, 3)]
    gate = [("lin", 0, -1), ("lin", 0, -1), ("sigmoid", 2, -1), ("mul", 1, 3), ("decay", 4, -1), ("lin", 0, -1), ("sigmoid", 6, -1), ("mul", 5, 7)]
    mlp = [("lin", 0, -1), ("relu", 1, -1), ("lin", 2, -1)]
    return {
        name: {"name": name, "program": p, "heads": h}
        for name, p, h in [
            ("softmax_1h", soft_qkv, 1),
            ("softmax_4h", soft_qkv, 4),
            ("standard_softmax_1h", soft_qkvo, 1),
            ("standard_softmax_4h", soft_qkvo, 4),
            ("linear_relu", linear, 4),
            ("polynomial_squared", polynomial, 4),
            ("gated_decay", gate, 1),
            ("mlp_only", mlp, 1),
        ]
    }


def discovered_programs() -> dict[str, dict]:
    """Frozen top architectures from the 48-try LLM search vs 960-try RL & random search."""
    return {
        "ncka": {
            "name": "Nonlinear contextual keys (LLM recursive #1)",
            "heads": 4,
            "program": [
                ["shift", 0, -1], ["lin", 1, -1], ["lin", 0, -1], ["add", 2, 3],
                ["relu", 4, -1], ["lin", 0, -1], ["score", 6, 5], ["exp", 7, -1],
                ["norm", 8, -1], ["lin", 0, -1], ["apply", 9, 10], ["lin", 11, -1],
            ],
        },
        "cka_linear": {
            "name": "Convolutional context keys (LLM recursive #2)",
            "heads": 4,
            "program": [
                ["shift", 0, -1], ["lin", 1, -1], ["lin", 0, -1], ["add", 2, 3],
                ["lin", 0, -1], ["score", 5, 4], ["exp", 6, -1], ["norm", 7, -1],
                ["lin", 0, -1], ["apply", 8, 9], ["lin", 10, -1],
            ],
        },
        "shift_diagmem": {
            "name": "Shifted attention with diagonal side memory (LLM recursive #3)",
            "heads": 4,
            "program": [
                ["lin", 0, -1], ["shift", 1, -1], ["lin", 0, -1], ["score", 3, 2],
                ["exp", 4, -1], ["norm", 5, -1], ["lin", 0, -1], ["apply", 6, 7],
                ["mul", 2, 7], ["cummean", 9, -1], ["mul", 10, 3], ["add", 8, 11],
            ],
        },
        "prev_key_curr_val": {
            "name": "Previous-key current-value attention (LLM zero-shot #1)",
            "heads": 4,
            "program": [
                ["shift", 0, -1], ["lin", 0, -1], ["lin", 1, -1], ["lin", 0, -1],
                ["score", 2, 3], ["exp", 5, -1], ["norm", 6, -1], ["apply", 7, 4],
                ["lin", 8, -1],
            ],
        },
        "rl_960_top1": {
            "name": "rl_0002 (RL 960 #1)",
            "heads": 1,
            "program": [
                ["exp", 0, -1], ["shift", 1, -1], ["lin", 0, -1], ["mul", 0, 3],
                ["lin", 1, -1], ["mul", 3, 4], ["exp", 0, -1], ["mul", 6, 6],
                ["sigmoid", 3, -1], ["relu", 3, -1], ["sigmoid", 6, -1], ["cummean", 4, -1],
            ],
        },
        "random_960_top1": {
            "name": "random_0617 (Random 960 #1)",
            "heads": 1,
            "program": [
                ["cummean", 0, -1], ["norm", 1, -1], ["norm", 1, -1], ["sigmoid", 0, -1],
                ["square", 1, -1], ["decay", 1, -1], ["square", 4, -1], ["lin", 6, -1],
                ["sigmoid", 5, -1], ["relu", 7, -1], ["square", 5, -1], ["square", 2, -1],
            ],
        },
    }
