"""Unit tests verifying causality, type safety, parameter matching, and drop-in layer correctness."""
import torch
from src.engine import Model, Controller, baselines, discovered_programs, canonical
from src.blind_engine import ScaffoldFreeModel, blind_discovered_programs
from src.modern_gpt import ModernGPT
from src.layers import LAYER_REGISTRY


def test_primitive_engine_causality_and_budgets():
    all_progs = {**baselines(), **discovered_programs()}
    for name, prop in all_progs.items():
        m = Model(prop["program"], heads=prop["heads"], budget=100000, layers=2, vocab=256, max_seq=64)
        assert m.nparams <= 100000, f"{name} exceeded budget: {m.nparams}"
        m.eval()
        x1 = torch.randint(0, 256, (2, 16))
        x2 = x1.clone()
        x2[:, 10:] = (x2[:, 10:] + 13) % 256
        with torch.no_grad():
            y1 = m(x1)[:, :10]
            y2 = m(x2)[:, :10]
        diff = (y1 - y2).abs().max().item()
        assert diff < 1e-5, f"{name} leaked future tokens! max diff={diff}"


def test_blind_engine_causality():
    for name, prop in blind_discovered_programs().items():
        m = ScaffoldFreeModel(prop["program"], heads=prop["heads"], budget=100000, layers=2, vocab=256, max_seq=64)
        assert m.nparams <= 100000
        m.eval()
        x1 = torch.randint(0, 256, (2, 16))
        x2 = x1.clone()
        x2[:, 8:] = (x2[:, 8:] + 7) % 256
        with torch.no_grad():
            y1 = m(x1)[:, :8]
            y2 = m(x2)[:, :8]
        assert (y1 - y2).abs().max().item() < 1e-5, f"{name} leaked future tokens"


def test_controller_samples_valid_programs():
    ctrl = Controller()
    for uniform in (True, False):
        for _ in range(10):
            prop, lp, ent = ctrl.sample(uniform=uniform)
            c = canonical(prop["program"])
            assert len(c) >= 1


def test_modern_gpt_causality_and_param_matching():
    base = ModernGPT(variant="standard", vocab_size=512, dim=64, n_layers=2, n_heads=4, base_mlp_hidden=176)
    base_params = base.nparams
    for variant in LAYER_REGISTRY:
        m = ModernGPT(variant=variant, vocab_size=512, dim=64, n_layers=2, n_heads=4, base_mlp_hidden=176)
        m.eval()
        # Extra-matrix variants must NEVER have more parameters than standard attention
        if variant in {"ncka_exact", "cka_linear", "ncka_diagmem"}:
            assert m.nparams <= base_params, f"{variant} has {m.nparams} > {base_params}"
        else:
            assert abs(m.nparams - base_params) / base_params < 0.005
        x1 = torch.randint(0, 512, (2, 20))
        x2 = x1.clone()
        x2[:, 11:] = (x2[:, 11:] + 29) % 512
        with torch.no_grad():
            y1 = m.forward_logits(x1)[:, :11]
            y2 = m.forward_logits(x2)[:, :11]
        diff = (y1 - y2).abs().max().item()
        assert diff < 1e-5, f"ModernGPT({variant}) leaked future tokens! max diff={diff}"
        # Backward sanity check
        m.train()
        loss = m(x1[:, :-1], x1[:, 1:])
        loss.backward()
        assert torch.isfinite(loss)
