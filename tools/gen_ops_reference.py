#!/usr/bin/env python3
"""Generate PyTorch reference values for the C++ op tests (tests/test_ops.cpp).

Writes tests/data/ops_reference.json, which is committed so CI does not need PyTorch. Inputs are float32;
expected outputs are computed in float64 from those exact float32 values.

Large cases (GPT-2-sized matmuls, LayerNorm over 768) do not store their inputs: both this script and the C++
test generate them with the same formula, `integer / 24.0` (or / 192.0) in float64, then rounded to float32.
Both steps are correctly rounded IEEE operations, so both sides get identical bits. The denominators are
multiples of 3 on purpose: with power-of-two denominators every product and sum would be exact in float32,
and the test would never exercise rounding. The JSON stores a float64 checksum of the inputs so a formula
mismatch fails loudly.

Usage:  python tools/gen_ops_reference.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "tests" / "data" / "ops_reference.json"


# Same formulas as in tests/test_ops.cpp (keep in sync; the checksum catches drift).
def formula_a(i: int, k: int) -> float:
    return float(((i * 31 + k * 17) % 23) - 11) / 24.0  # activations in [-0.46, 0.46]


def formula_b(k: int, j: int) -> float:
    return float(((k * 13 + j * 7) % 19) - 9) / 192.0  # weights in [-0.047, 0.047]


def make(rows: int, cols: int, f) -> torch.Tensor:
    """Formula values rounded to float32 (as the C++ test does), held in float64."""
    t = torch.tensor([[f(r, c) for c in range(cols)] for r in range(rows)], dtype=torch.float64)
    return t.float().double()


def f32(t: torch.Tensor) -> torch.Tensor:
    """Round to float32 (the C++ input), then compute in float64."""
    return t.float().double()


def to_list(t: torch.Tensor):
    return t.tolist()


def main() -> None:
    gen = torch.Generator().manual_seed(1234)
    randn = lambda *shape, scale=1.0: f32(torch.randn(*shape, generator=gen, dtype=torch.float64) * scale)
    cases: dict = {}

    # --- matmul / matmul_bt: small, stored inputs ---
    a, b = randn(3, 5), randn(5, 4)
    cases["matmul_small"] = {"a": to_list(a), "b": to_list(b), "expected": to_list(a @ b)}
    a, b = randn(3, 5), randn(4, 5)
    cases["matmul_bt_small"] = {"a": to_list(a), "b": to_list(b), "expected": to_list(a @ b.T)}

    # --- GPT-2-sized, formula inputs: attention projection (K = 768) and MLP down-projection (K = 3072) ---
    for name, (m, k, n) in {"matmul_768": (4, 768, 64), "matmul_3072": (2, 3072, 32)}.items():
        a, b = make(m, k, formula_a), make(k, n, formula_b)
        cases[name] = {"m": m, "k": k, "n": n, "checksum": float(a.sum() + 2 * b.sum()), "expected": to_list(a @ b)}
    m, k, n = 4, 768, 64
    a, bt = make(m, k, formula_a), make(n, k, lambda j, kk: formula_b(kk, j))  # b stored as [N, K]
    cases["matmul_bt_768"] = {"m": m, "k": k, "n": n, "checksum": float(a.sum() + 2 * bt.sum()),
                              "expected": to_list(a @ bt.T)}

    # --- LayerNorm ---
    x, g, bias = randn(2, 5), randn(5), randn(5)
    cases["layernorm_small"] = {"x": to_list(x), "gamma": to_list(g), "beta": to_list(bias), "eps": 1e-5,
                                "expected": to_list(F.layer_norm(x, (5,), g, bias, eps=1e-5))}
    # 768 wide, shifted by +3 so the mean is large compared with the spread (exercises the two-pass variance).
    x = make(3, 768, lambda i, j: formula_a(i, j) + 3.0)
    g = make(1, 768, lambda _, j: 1.0 + formula_b(j, 0))[0]
    bias = make(1, 768, lambda _, j: formula_b(j, 1))[0]
    cases["layernorm_768"] = {"rows": 3, "cols": 768, "eps": 1e-5,
                              "checksum": float(x.sum() + 2 * g.sum() + 3 * bias.sum()),
                              "expected": to_list(F.layer_norm(x, (768,), g, bias, eps=1e-5))}

    # --- softmax (masked rows use -inf, which JSON cannot hold: those are tested by hand in C++) ---
    x = torch.cat([randn(2, 6, scale=3.0), f32(torch.tensor([[1000.0, 1001.0, 999.5, 1000.25, 998.0, 1002.0]],
                                                             dtype=torch.float64)), randn(1, 6, scale=30.0)])
    cases["softmax"] = {"x": to_list(x), "expected": to_list(torch.softmax(x, dim=-1))}

    # --- GELU (tanh approximation, as GPT-2's "gelu_new") ---
    from transformers.activations import NewGELUActivation

    xs = [i / 4 for i in range(-40, 41)] + [1e-6, -1e-6, 1e-3, -1e-3, 0.1, -0.75, 5.5, -5.5, 30.0, -30.0]
    x = f32(torch.tensor(xs, dtype=torch.float64))
    y = F.gelu(x, approximate="tanh")
    assert (y - NewGELUActivation()(x)).abs().max().item() < 1e-12, "F.gelu(tanh) differs from HF's gelu_new"
    one = torch.tensor([1.0], dtype=torch.float64)
    cases["gelu"] = {"x": to_list(x), "expected": to_list(y),
                     "at_one_tanh": F.gelu(one, approximate="tanh").item(),
                     "at_one_erf": F.gelu(one, approximate="none").item()}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"generator": "tools/gen_ops_reference.py", "torch": torch.__version__,
                               "cases": cases}, indent=None, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(REPO_ROOT)} ({OUT.stat().st_size / 1024:.1f} KB, {len(cases)} cases)")
    print(f"gelu(1): tanh {cases['gelu']['at_one_tanh']:.7f}  erf {cases['gelu']['at_one_erf']:.7f}  "
          f"diff {abs(cases['gelu']['at_one_tanh'] - cases['gelu']['at_one_erf']):.2e}")


if __name__ == "__main__":
    main()
