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

## 2026-12-01 — ctest reported skipped tests as passed, then every test as skipped
- **Symptom:** The `Gpt2Checkpoint.*` tests call `GTEST_SKIP()` when `models/`/`reference/` are missing (as in CI).
  ctest still printed them as `Passed`, so a green CI would have hidden that the real checkpoint was never checked.
  The first fix, `SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"`, overcorrected: ctest marked **all 26** tests as
  Skipped, while the summary still said "100% tests passed".
- **How I found the cause:** I ran the gtest binary directly with `--gtest_filter` (correct: 2 OK, or 2 SKIPPED),
  then compared it with ctest. `gtest_discover_tests(... PROPERTIES ...)` writes the properties into a generated script,
  which adds one more round of escaping. The backslashes were consumed, so the regex became the character class
  `[  SKIPPED ]` (a space or one of S K I P E D), which matches almost any output line.
- **Fix:** `SKIP_REGULAR_EXPRESSION "SKIPPED"`, a plain word with no regex metacharacters. A passing gtest never prints it.
- **Before / after:** with the data present, 26 passed, 0 skipped. Without `reference/weights_summary.json`,
  24 passed and exactly the 2 `Gpt2Checkpoint` tests skipped. (Before the fix: 26 "passed", or 26 "skipped".)

## 2026-12-01 — safetensors loader: copy, don't mmap; attn.bias is loaded too
- The loader reads each tensor into its own `std::vector<float>`. The data section starts at byte 14,291, which is
  not 4-byte aligned, so mmap + `float*` would be UB. I confirmed that UBSan flags such a load with
  "load of misaligned address … requires 4 byte alignment".
- Loading the full 548 MB file takes ~0.5 s (Release, WSL2), once per process. It is not worth optimizing now.
- The loader stays generic and also loads the 12 `h.*.attn.bias` mask buffers (48 MB that the model never reads).
  If the memory matters (e.g. under the server's memory limits in week 4), add an optional name filter to `load()`.

## 2026-12-16 — Block 0 "fails" 1e-4 at the MLP: float32 rounding, not a bug (step 1.7)
- **Symptom:** every stage of block 0 matched PyTorch to ~1e-5 up to `ln_2`, then `mlp` and the block output were
  1.3e-4 off (prompt `long`), over the absolute 1e-4 tolerance. Running each of the 12 layers from the reference input
  was worse: up to 5.6e-3 (layer 2, prompt `single`).
- **How I found the cause:** the stage-by-stage table showed the error appear only after the MLP, so the attention
  layout, the mask and the softmax were fine. Then I ran each block in **float64** in PyTorch on the same float32
  input, as the exact answer, and measured both implementations against it:

  | | PyTorch float32 vs float64 | ours vs float64 |
  | --- | --- | --- |
  | block 0, `long` | 1.5e-5 | 1.3e-4 |
  | layer 2, `single` | 6.0e-4 | 5.0e-3 |
  | layer 11, `single` | **1.25e-3** | 1.4e-3 |
  | relative error | | ~5e-6 everywhere |

  Two findings:
  1. **The absolute 1e-4 tolerance is impossible past the first layers, even for PyTorch.** The residual stream reaches
     ~3000 from layer 2 on, and one float32 ulp at 3000 is 2.4e-4. PyTorch's own float32 output is off by up to
     1.25e-3.
  2. **We are up to ~13x worse than PyTorch, because of the naive matmul's summation order**, not because of a bug.
     It adds all K products into one float accumulator, one after another. A temporary switch to a `double`
     accumulator brought block 0 down to 3.8e-5, so the matmul is the cause. A float32 simulation of `mlp.c_proj`
     (K = 3072) on the real activations, against float64:

     | summation order | layer 2 `single` | layer 2 `short` | block 0 `long` |
     | --- | --- | --- | --- |
     | naive, 1 accumulator (ours today) | 5.35e-3 | 4.19e-3 | 9.1e-5 |
     | 8 partial sums (one AVX2 register) | 2.6e-4 | 3.9e-5 | 2.6e-5 |
     | 32 partial sums (4 AVX2 registers) | 2.6e-4 | 3.9e-5 | 1.8e-5 |
     | PyTorch (MKL) | 5.1e-4 | 4.5e-5 | 2.6e-5 |

     The naive row reproduces the C++ number (5.0e-3), which confirms the diagnosis. **The naive summation is the
     worst case.** SIMD with several accumulators splits the sum into short chains and is 20x–100x *more* accurate,
     slightly better than MKL. (My first explanation said SIMD would "bring the error back". That was wrong; this
     table corrects it.)
- **Fix:** no code fix: the matmul stays float32 and naive until week 3. The comparison rule changed (CLAUDE.md,
  PLAN.md, `bm::ref::tolerance`):
  - **Tolerance:** max |ours − ref| ≤ 1e-4 · max(1, max |ref|). For tensors with values up to 1 this is exactly the old
    rule. It only grows where the values themselves are large.
  - **Second check for block outputs:** `tools/export_reference.py` now also writes `block_XX.f64` (float64 run of each
    block on the float32 reference input), and the test requires |ours − f64| ≤ 20 · |torch32 − f64|.
    Measured worst ratio: **8.1x** on the deterministic reference (see the CI follow-up below). Expect it to drop
    once the matmul uses SIMD.
  - **Limit of the second check:** it also takes the maximum over the whole tensor, so it is not a per-element check.
    Injecting an error into the smallest element of each block output, the tolerance catches it only from ~0.3
    (layers 2–10), while the ratio check catches it from ~4e-4–1e-2 (3e-2 in layer 11, `single`). That is 10x–1000x
    better than the tolerance alone, but small elements are still not checked one by one.
- **CI follow-up: the reference itself depended on the CPU.** Locally the worst ratio was 12.9x. On the same commit,
  one CI run passed and the other failed at **27.4x**. Each run had generated its own reference on a different runner.
  Our error was the same everywhere (~5e-3 in layer 2; our code is deterministic and has no FMA). PyTorch's error
  changed: in layer 2, `single`, it was 6.0e-4 locally and 1.85e-4 on the runner. MKL picks its sgemm kernel per CPU
  (AVX2 / AVX-512), so the ratio's denominator depended on where the reference was made. Fix in
  `export_reference.py`:
  - `MKL_CBWR=COMPATIBLE` (MKL's mode for reproducible results across CPUs);
  - `torch.set_num_threads(1)`. MKL_CBWR alone was not enough: the output was identical for 1/2/4/16 threads but
    different with the default 22;
  - `ATEN_CPU_CAPABILITY=avx2`. PyTorch's own kernels (softmax, LayerNorm, GELU) are also dispatched per CPU,
    outside MKL's control. With only the two settings above, both CI runners agreed with each other but not with my
    laptop (AVX2 only): all 36 printed per-block errors were identical, but the content hash differed. Locally,
    `ATEN_CPU_CAPABILITY=default` vs `avx2` changes the hash, which confirmed the cause;
  - a SHA-256 of all output files in `index.json` and in the log.

  Checked locally by emulating other CPUs with `MKL_ENABLE_INSTRUCTIONS`: the hash is identical for AVX2 and AVX-512.
  The final check is that the CI log prints the same hash as a local run.
  In COMPATIBLE mode PyTorch's float32 error in layer 2 is 4.5e-3, close to our naive matmul, so the worst ratio
  dropped to 8.1x.
- **Before / after:** before: `Block0` and `Blocks` failed (1.3e-4 > 1e-4 at block 0; 7–8 of 12 layers per prompt
  over 1e-4). After: all pass. Block 0 output 1.4e-4 against a tolerance of 9.5e-3. Worst ratio vs PyTorch 8.1x
  (limit 20x), on a reference that is bit-identical locally and in CI.
