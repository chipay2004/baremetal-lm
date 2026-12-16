# baremetal-lm

[![CI](https://github.com/chipay2004/baremetal-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/chipay2004/baremetal-lm/actions/workflows/ci.yml)

A from-scratch LLM inference engine in C++ (starting with GPT-2 small) — no PyTorch, no ML libraries — optimized with threads, SIMD and int8, and served as a live streaming HTTP API.

> 🚧 Work in progress (started December 2026).

## Roadmap
- [ ] **Correct:** safetensors loader + full forward pass, every layer validated against PyTorch (max abs diff ≤ 1e-4 · max(1, max|ref|), plus a float64 check)
- [ ] **Generates text:** byte-level BPE tokenizer, sampling, KV-cache
- [ ] **Fast:** profiling, cache-friendly matmul, multithreading, AVX2/FMA, perplexity evaluation on WikiText-2, int8 quantization; compared with PyTorch CPU and llama.cpp
- [ ] **Live:** OpenAI-compatible API (`/v1/completions`, SSE streaming), concurrent requests, ARM/NEON port, deployed to a cloud VM and load-tested

## Benchmarks
See [BENCHMARKS.md](BENCHMARKS.md). Engineering notes and bugs found along the way: [DEVLOG.md](DEVLOG.md).

## Build
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

Options (all off by default):
- `-DBAREMETAL_NATIVE=ON` — compile with `-march=native` (for benchmarks; off in CI so binaries stay portable).
- `-DBAREMETAL_SANITIZE=ON` — AddressSanitizer + UndefinedBehaviorSanitizer (use with a Debug build; on in CI).

## Reference data
The engine is checked layer by layer against PyTorch. Python is used only to produce these references,
never at runtime.

```bash
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt   # CPU-only torch, pinned versions
.venv/bin/python tools/export_reference.py
```

This downloads GPT-2 small (pinned revision, safetensors only, ~550 MB) to `models/gpt2/`, runs three
fixed prompts (`single`, `short`, `long`) with eager attention in float32, and writes to `reference/`:
- `index.json`: model revision, library versions, and for each prompt its text, token ids, and tensor list (file, shape).
- `weights_summary.json`: for every checkpoint tensor, written with Python's `safetensors` library: shape, first values
  and float64 sums. The C++ loader test compares against it, so the loader is not checked against its own parsing.
- `<prompt>/<tensor>.bin`: raw float32, little-endian, row-major, no header, batch dimension removed.
  Tensors: `embeddings`, `block_00` … `block_11`, `ln_f`, `logits`, plus block 0 internals for debugging
  (`ln_1`, `qkv`, `q`/`k`/`v` per head, `attn_probs`, `attn_merged`, `attn`, `ln_2`, `mlp`).
- `<prompt>/block_XX.f64.bin`: raw float64. Block `XX` run in float64 on the same float32 input as the C++ test.
  It is the exact answer, so the tests can tell float32 rounding from a real bug.

Comparison rule: max |ours − ref| ≤ 1e-4 · max(1, max |ref|). For block outputs there is also a second check:
our error against float64 must be at most 20× PyTorch's float32 error against float64.

The script ends with self-checks (tied output embedding, Conv1D `[in, out]` layout, head split, causal mask,
file round-trip, float32 blocks close to float64) and exits non-zero if any fail. `python tools/export_reference.py --list-tensors` prints the
safetensors header. `models/` and `reference/` are git-ignored.

Tests that need these files (e.g. `Gpt2Checkpoint.*`, `Embedding.MatchesReference`) are reported by ctest as
**Skipped** when they are missing. With `BAREMETAL_REQUIRE_REFERENCE=1` they **fail** instead. CI sets it, and a
separate `reference` job generates the data once and caches it (`actions/cache`, keyed on the export script and
its requirements), so a green CI means the engine was actually compared against PyTorch.
