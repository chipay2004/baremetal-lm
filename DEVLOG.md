# Dev log

One entry per non-trivial problem: what I saw, how I found the cause, the fix, numbers before/after.

<!-- Template
## YYYY-MM-DD — short title
- **Symptom:**
- **How I found the cause:**
- **Fix:**
- **Before / after:**
-->

## 2026-12-01 — Day one: what the GPT-2 checkpoint really contains
Not a bug: the facts the C++ code will rely on, read from the real files rather than from memory
(`python tools/export_reference.py --list-tensors`, `models/gpt2/config.json`).
Checkpoint: `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

**config.json** (matches the facts list in PLAN.md): vocab 50257, n_positions/n_ctx 1024, n_embd 768,
n_layer 12, n_head 12 (head dim 64), layer_norm_epsilon 1e-5, activation `gelu_new` (tanh approximation).
MLP hidden size is not in the config (`n_inner: null`) → 4 × 768 = 3072, confirmed by the weight shapes.

**model.safetensors** — 548,105,171 bytes, 160 tensors, all `F32`, `__metadata__ = {"format": "pt"}`.

| name (per block `h.{0..11}.`) | shape | note |
| --- | --- | --- |
| `ln_1.weight`, `ln_1.bias` | [768] | |
| `attn.c_attn.weight` / `.bias` | [768, 2304] / [2304] | Conv1D: **[in, out]**; columns are q \| k \| v |
| `attn.c_proj.weight` / `.bias` | [768, 768] / [768] | [in, out] |
| `ln_2.weight`, `ln_2.bias` | [768] | |
| `mlp.c_fc.weight` / `.bias` | [768, 3072] / [3072] | [in, out] |
| `mlp.c_proj.weight` / `.bias` | [3072, 768] / [768] | [in, out] |
| `attn.bias` | [1, 1, 1024, 1024] | **not a weight**: the causal mask (lower-triangular ones). Skip it; 12 × 4 MiB = 48 MiB wasted if loaded |

| name (top level) | shape | note |
| --- | --- | --- |
| `wte.weight` | [50257, 768] | token embedding, also the output projection (tied) |
| `wpe.weight` | [1024, 768] | position embedding |
| `ln_f.weight`, `ln_f.bias` | [768] | |

Surprises / things the loader (step 1.3) must handle:
- **No `transformer.` prefix and no `lm_head.weight`** in the file, unlike the PyTorch `state_dict()` names.
  The output projection must use `wte.weight` (tied).
- **Data is not 4-byte aligned.** Header length is 14,283, so the data section starts at byte 8 + 14,283 = 14,291
  (14,291 mod 4 = 3). Casting an mmap'd pointer to `float*` would be misaligned access (UB; UBSan's
  alignment check will flag it). The loader must copy into aligned memory (or memcpy per element).
- Tensors are stored in no particular order (offsets are not in name order), but the data section has
  no gaps: offsets start at 0, are contiguous, and end exactly at the file size. The loader can check this.

Reference export check (`tools/export_reference.py`, eager attention): embeddings == wte[ids] + wpe[pos],
logits == ln_f @ wte.T, and HF's q/k/v == our manual head split of c_attn — all with diff 0.
Two consecutive runs give byte-identical `.bin` files.
