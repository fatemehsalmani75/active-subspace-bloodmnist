# Phase 6 code on random data: pytest -q tests/test_phase6.py
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asnet.models import build_model
from asnet.robust import shifted_penalty_finetune, spectral_finetune
from phase6 import signflip_p


def _setup():
    torch.manual_seed(0)
    X, y = torch.rand(32, 3, 32, 32) * 2 - 1, torch.randint(0, 4, (32,))
    return build_model("smallcnn", 4, 32), DataLoader(TensorDataset(X, y), batch_size=16)


def test_penalty_runs_and_lowers_gradient():
    import copy
    base, loader = _setup()
    def grad_norm(m):
        x, y = next(iter(loader)); x = x.clone().requires_grad_(True)
        return torch.autograd.grad(torch.nn.functional.cross_entropy(m(x), y, reduction="sum"), x)[0].pow(2).sum().item()
    for shift in ("active", "random", "none"):
        free, _ = shifted_penalty_finetune(copy.deepcopy(base), loader, 0.0, 1.0, shift, epochs=5, log=lambda *a: None)
        pen, _ = shifted_penalty_finetune(copy.deepcopy(base), loader, 10.0, 1.0, shift, epochs=5, log=lambda *a: None)
        assert grad_norm(pen) < grad_norm(free)


def test_no_shift_equals_trace_penalty():
    import copy
    base, loader = _setup()
    a, _ = shifted_penalty_finetune(copy.deepcopy(base), loader, 0.5, 1.0, "none", epochs=1, log=lambda *a: None)
    b, _ = spectral_finetune(copy.deepcopy(base), loader, 0.5, mode="trace", epochs=1, log=lambda *a: None)
    for p, q in zip(a.parameters(), b.parameters()):     # no batch norm here, so the two codes must agree
        assert torch.allclose(p, q, atol=1e-5)


def test_signflip():
    assert signflip_p([1, 1, 1, 1, 1]) == 1 / 32
    assert signflip_p([1, -1]) == 0.75
    assert signflip_p(np.zeros(3)) == 1.0
