#!/usr/bin/env python3
"""Export PyTorch reference activations for GPT-2 small.

Downloads the checkpoint to models/gpt2/, runs fixed prompts through Hugging Face's GPT-2
(float32, eager attention) and writes every intermediate the C++ engine is checked against:

    reference/index.json            metadata + per prompt: text, token ids, tensor list
    reference/weights_summary.json  per checkpoint tensor: shape, first values, sums (for the C++ loader test)
    reference/<prompt>/<name>.bin   raw little-endian, row-major, no header; float32 unless index.json says F64

Besides the float32 run, every block is also run in float64 (block_XX.f64): the error-free answer for the same
float32 input, which separates "float32 rounding" from "a real bug" when comparing the C++ engine.

Usage:
    python tools/export_reference.py                 # download (if needed) + export + self-checks
    python tools/export_reference.py --list-tensors  # print the safetensors header and exit

Reference tooling only: never part of the engine's runtime path.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

# Bit-reproducible float32 output on any x86 CPU. Without this, MKL picks its sgemm kernel per CPU (AVX2 / AVX-512),
# and the reference generated on a CI runner differed from the one generated locally (PyTorch's float32 error in
# block 2 was 1.85e-4 on one machine and 6.0e-4 on another, which made the "within 20x of PyTorch" test flaky).
# MKL reads this when it loads, so it must be set before `import torch`. See also torch.set_num_threads(1) in main().
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
# PyTorch's own kernels (softmax, LayerNorm, GELU, ...) are dispatched per CPU too, outside MKL's control: on an AVX-512
# runner they produced a different reference than on an AVX2 laptop. Pin them to AVX2, which every x86-64 CI runner has.
os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "openai-community/gpt2"
# Pinned checkpoint commit: the reference must not change if the Hub repo is updated.
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_DIR = REPO_ROOT / "models" / "gpt2"
REF_DIR = REPO_ROOT / "reference"
MODEL_FILES = ["model.safetensors", "config.json", "vocab.json", "merges.txt"]

# Fixed prompts. ASCII only for now (our own tokenizer arrives in step 2.1; token ids are saved anyway).
PROMPTS = {
    # One token: attention can only look at itself. Catches off-by-one errors in the causal mask.
    "single": "The",
    "short": "Hello, my name is",
    # Long enough that the causal mask and position embeddings are exercised for real.
    "long": (
        "In 1969, Apollo 11 landed on the Moon. Neil Armstrong and Buzz Aldrin spent about 21 hours "
        "on the surface, while Michael Collins stayed in orbit. They collected 47.5 pounds of lunar "
        "material, planted a flag, and returned safely to Earth on July 24. Today, more than 50 years "
        "later, engineers still study the mission's computer: it had 4 KB of RAM and ran at 1.024 MHz."
    ),
}

TOL = 1e-5  # self-check tolerance (PyTorch vs. PyTorch: should be ~0)
FILE_DTYPE = {torch.float32: "<f4", torch.float64: "<f8"}
INDEX_DTYPE = {torch.float32: "F32", torch.float64: "F64"}


# ---------------------------------------------------------------------------------------------
# Download + safetensors header
# ---------------------------------------------------------------------------------------------

def download_model() -> str:
    """Download the needed files (only safetensors, not .bin/TF/Flax) at the pinned revision."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR, allow_patterns=MODEL_FILES)
    return MODEL_REVISION


def read_safetensors_header(path: Path) -> dict:
    """Same algorithm the C++ loader will use: u64 little-endian header length, then a JSON header."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(header_len))


def list_tensors(path: Path) -> None:
    header = read_safetensors_header(path)
    meta = header.pop("__metadata__", None)
    print(f"{path}  ({len(header)} tensors, __metadata__={meta})")
    print(f"{'name':<28} {'dtype':<6} {'shape':<16} {'data_offsets'}")
    for name in sorted(header, key=_natural_key):
        info = header[name]
        print(f"{name:<28} {info['dtype']:<6} {str(info['shape']):<16} {info['data_offsets']}")


def write_weights_summary(path: Path, out: Path) -> int:
    """Per-tensor summary written with Python's safetensors library: an independent source of truth for
    the C++ loader test (checking our parser against its own reading of the header would prove nothing).
    For each tensor: dtype, shape, first 8 values, float64 sum and sum of absolute values."""
    from safetensors.numpy import load_file

    tensors = load_file(path)
    summary = {}
    for name in sorted(tensors, key=_natural_key):
        a = tensors[name]
        flat = a.reshape(-1)
        summary[name] = {
            "dtype": {np.dtype("float32"): "F32"}.get(a.dtype, str(a.dtype)),
            "shape": list(a.shape),
            # float32 -> Python float (float64) is exact, and json writes a round-trippable repr.
            "first": [float(x) for x in flat[:8]],
            "sum": float(flat.sum(dtype=np.float64)),
            "abs_sum": float(np.abs(flat).sum(dtype=np.float64)),
        }
    out.write_text(json.dumps({"file": "models/gpt2/model.safetensors", "revision": MODEL_REVISION,
                               "tensors": summary}, indent=1) + "\n")
    return len(summary)


def _natural_key(name: str):
    return [int(p) if p.isdigit() else p for p in name.replace(".", " . ").split()]


# ---------------------------------------------------------------------------------------------
# Capture intermediates
# ---------------------------------------------------------------------------------------------

def run_prompt(model, token_ids: list[int]) -> dict[str, torch.Tensor]:
    """Run one prompt; return {tensor_name: tensor without batch dim}."""
    captured: dict[str, torch.Tensor] = {}
    handles = []
    tr = model.transformer
    block0 = tr.h[0]

    def save_output(name):
        def hook(_module, _args, output):
            out = output[0] if isinstance(output, tuple) else output
            captured[name] = out.detach()
        return hook

    def save_input(name):
        def hook(_module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            captured[name] = x.detach()
        return hook

    # Embedding output = input of block 0 (dropout is identity in eval mode).
    handles.append(block0.register_forward_pre_hook(save_input("embeddings"), with_kwargs=True))
    for i, block in enumerate(tr.h):
        handles.append(block.register_forward_hook(save_output(f"block_{i:02d}")))
    handles.append(tr.ln_f.register_forward_hook(save_output("ln_f")))

    # Block 0 internals, in computation order.
    handles.append(block0.ln_1.register_forward_hook(save_output("block_00.ln_1")))
    handles.append(block0.attn.c_attn.register_forward_hook(save_output("block_00.qkv")))
    handles.append(block0.attn.c_proj.register_forward_pre_hook(save_input("block_00.attn_merged"),
                                                                with_kwargs=True))
    handles.append(block0.attn.register_forward_hook(save_output("block_00.attn")))
    handles.append(block0.ln_2.register_forward_hook(save_output("block_00.ln_2")))
    handles.append(block0.mlp.register_forward_hook(save_output("block_00.mlp")))

    # q/k/v straight from HF's own _split_heads (called query, key, value in that order),
    # so the reference is HF's layout, not our re-derivation of it.
    split_outputs: list[torch.Tensor] = []
    original_split = block0.attn._split_heads

    def recording_split(tensor, num_heads, head_dim):
        out = original_split(tensor, num_heads, head_dim)
        split_outputs.append(out.detach())
        return out

    block0.attn._split_heads = recording_split
    try:
        with torch.no_grad():
            ids = torch.tensor([token_ids], dtype=torch.long)
            out = model(ids, output_attentions=True, use_cache=False)
    finally:
        del block0.attn._split_heads  # restore the class method
        for h in handles:
            h.remove()

    if len(split_outputs) != 3:
        sys.exit(f"expected 3 _split_heads calls (q, k, v) in block 0, got {len(split_outputs)}: "
                 "HF's attention implementation changed; update the capture code")
    captured["block_00.q"], captured["block_00.k"], captured["block_00.v"] = split_outputs
    captured["block_00.attn_probs"] = out.attentions[0].detach()  # after mask + softmax
    captured["logits"] = out.logits.detach()

    # Drop the batch dimension: [1, ...] -> [...].
    result = {}
    for name, t in captured.items():
        assert t.shape[0] == 1, (name, t.shape)
        assert t.dtype == torch.float32, (name, t.dtype)
        result[name] = t[0].contiguous()
    return result


def run_blocks_f64(model, t: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Block i in float64, fed the float32 reference input of block i (embeddings or block_{i-1}).

    The float32 run has rounding error of its own: up to ~1e-3 in the deep layers, where the residual stream
    reaches ~3000 and one float32 ulp is 2.4e-4. This is the exact answer for the same input, so a C++ test
    can ask "is our error comparable to PyTorch's?" instead of only "are we close to PyTorch?"."""
    result = {}
    for i, block in enumerate(model.transformer.h):
        x = t["embeddings" if i == 0 else f"block_{i - 1:02d}"]
        block64 = copy.deepcopy(block).double()  # the weights are float32 values, so the upcast is exact
        with torch.no_grad():
            out = block64(x.double().unsqueeze(0))[0]
        result[f"block_{i:02d}.f64"] = out[0].contiguous()
    return result


# ---------------------------------------------------------------------------------------------
# Self-checks: confirm our understanding of the model before C++ code relies on it
# ---------------------------------------------------------------------------------------------

def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def check(label: str, diff: float, tol: float = TOL) -> bool:
    ok = diff <= tol
    print(f"    [{'ok' if ok else 'FAIL'}] {label}: max abs diff {diff:.3e}")
    return ok


def self_checks(model, token_ids: list[int], t: dict[str, torch.Tensor], prompt_dir: Path) -> bool:
    tr = model.transformer
    n_head, d_model = model.config.n_head, model.config.n_embd
    head_dim = d_model // n_head
    seq = len(token_ids)
    ids = torch.tensor(token_ids)
    ok = True

    # 1. Embeddings are wte[token] + wpe[position].
    emb = tr.wte.weight[ids] + tr.wpe.weight[:seq]
    ok &= check("embeddings == wte[ids] + wpe[pos]", max_diff(emb, t["embeddings"]))

    # 2. lm_head is tied to wte and has no bias.
    assert model.lm_head.bias is None
    assert model.lm_head.weight.data_ptr() == tr.wte.weight.data_ptr(), "lm_head not tied to wte"
    ok &= check("logits == ln_f @ wte.T", max_diff(t["ln_f"] @ tr.wte.weight.T, t["logits"]))

    # 3. Conv1D stores weights as [in, out] (transposed vs. nn.Linear).
    shape = tuple(tr.h[0].attn.c_attn.weight.shape)
    shape_ok = shape == (d_model, 3 * d_model)
    print(f"    [{'ok' if shape_ok else 'FAIL'}] c_attn.weight is [in, out] = {shape}")
    ok &= shape_ok

    # 4. Every file on disk round-trips exactly.
    worst = 0.0
    for name, tensor in t.items():
        back = np.fromfile(prompt_dir / f"{name}.bin", dtype=FILE_DTYPE[tensor.dtype]).reshape(tensor.shape)
        worst = max(worst, float(np.abs(back - tensor.numpy()).max()))
    ok &= check(f"{len(t)} .bin files re-read from disk", worst, tol=0.0)

    # 5. Head split layout: qkv[seq, 3*768] -> q|k|v, each [seq, 12, 64] -> [12, seq, 64].
    q, k, v = t["block_00.qkv"].split(d_model, dim=-1)
    split = lambda x: x.view(seq, n_head, head_dim).transpose(0, 1)
    diff = max(max_diff(split(q), t["block_00.q"]), max_diff(split(k), t["block_00.k"]),
               max_diff(split(v), t["block_00.v"]))
    ok &= check("manual head split of qkv == HF q/k/v", diff, tol=0.0)

    # 6. Attention probabilities: rows sum to 1, future positions are exactly 0.
    probs = t["block_00.attn_probs"]
    ok &= check("attn_probs rows sum to 1", max_diff(probs.sum(-1), torch.ones(n_head, seq)))
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    ok &= check("attn_probs future positions == 0", probs[:, future].abs().max().item() if seq > 1 else 0.0,
                tol=0.0)

    # 7. The float32 blocks are close to the float64 ones (a gross mismatch would mean the f64 run is wrong).
    errors = [max_diff(t[f"block_{i:02d}"].double(), t[f"block_{i:02d}.f64"]) for i in range(len(tr.h))]
    print("    float32 vs float64 per block: " + " ".join(f"{e:.1e}" for e in errors))
    ok &= check("worst block float32 vs float64", max(errors), tol=1e-2)
    return ok


# ---------------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-tensors", action="store_true", help="print the safetensors header and exit")
    args = parser.parse_args()

    if sys.byteorder != "little":
        sys.exit("this script writes little-endian float32; run it on a little-endian machine")

    revision = download_model()
    if args.list_tensors:
        list_tensors(MODEL_DIR / "model.safetensors")
        return 0

    REF_DIR.mkdir(parents=True, exist_ok=True)
    n = write_weights_summary(MODEL_DIR / "model.safetensors", REF_DIR / "weights_summary.json")
    print(f"wrote reference/weights_summary.json ({n} tensors)")

    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.manual_seed(0)
    # One thread: with MKL_CBWR alone, the output still changed with the thread count (22 vs 1/2/4/16 threads).
    torch.set_num_threads(1)
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_DIR)
    # eager = the plain matmul -> mask -> softmax -> matmul we implement in C++ (not fused SDPA).
    model = GPT2LMHeadModel.from_pretrained(MODEL_DIR, torch_dtype=torch.float32, attn_implementation="eager")
    model.eval()

    index = {
        "format": "little-endian, row-major, no header, dtype per tensor (F32 or F64); "
                  "shapes exclude the batch dimension",
        "model_id": MODEL_ID,
        "revision": revision,
        "determinism": {"MKL_CBWR": os.environ["MKL_CBWR"], "torch_threads": torch.get_num_threads(),
                        "aten_cpu_capability": torch.backends.cpu.get_cpu_capability()},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__},
        "prompts": {},
    }

    all_ok = True
    content_hash = hashlib.sha256()  # over every tensor file, in a fixed order: compare local vs. CI output
    for prompt_name, text in PROMPTS.items():
        token_ids = tokenizer.encode(text)
        tensors = run_prompt(model, token_ids)
        tensors.update(run_blocks_f64(model, tensors))

        prompt_dir = REF_DIR / prompt_name
        prompt_dir.mkdir(parents=True, exist_ok=True)
        entries = {}
        for name, tensor in tensors.items():
            tensor.numpy().astype(FILE_DTYPE[tensor.dtype]).tofile(prompt_dir / f"{name}.bin")
            entries[name] = {"file": f"{prompt_name}/{name}.bin", "shape": list(tensor.shape),
                             "dtype": INDEX_DTYPE[tensor.dtype]}
        index["prompts"][prompt_name] = {"text": text, "token_ids": token_ids, "tensors": entries}
        for name in sorted(entries):
            content_hash.update((prompt_dir / f"{name}.bin").read_bytes())

        next_token = int(tensors["logits"][-1].argmax())
        print(f"{prompt_name}: {len(token_ids)} tokens, {len(tensors)} tensors -> {prompt_dir.relative_to(REPO_ROOT)}/"
              f"  (greedy next token: {tokenizer.decode([next_token])!r})")
        all_ok &= self_checks(model, token_ids, tensors, prompt_dir)

    index["content_sha256"] = content_hash.hexdigest()
    (REF_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"content sha256 {index['content_sha256']}  (MKL_CBWR={os.environ['MKL_CBWR']}, "
          f"{torch.get_num_threads()} thread, ATen {torch.backends.cpu.get_cpu_capability()})")
    print(f"wrote {(REF_DIR / 'index.json').relative_to(REPO_ROOT)}  (revision {revision})")

    if not all_ok:
        print("SELF-CHECKS FAILED", file=sys.stderr)
        return 1
    print("all self-checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
