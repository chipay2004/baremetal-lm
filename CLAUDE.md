# baremetal-lm — LLM inference engine in C++ from scratch (starting with GPT-2)

## What this project is
A from-scratch C++ inference engine for GPT-2 small (124M), with no ML libraries in the engine.
It is then optimized (threads, SIMD, int8) and wrapped in a streaming HTTP server deployed to a cloud VM.
Purpose: a portfolio project for student software-engineering positions (C++, systems, performance, AI infra).

## Hard rules
- The C++ engine uses no ML libraries (no PyTorch/libtorch, ONNX, GGML, Eigen, BLAS).
  Allowed: the standard library, GoogleTest, a JSON parser for safetensors headers, cpp-httplib for the server.
- Python is only for reference outputs, tests and benchmarks (PyTorch + transformers), never in the runtime path.
- Correctness before speed: every op and every layer is checked against PyTorch reference dumps
  (max abs diff <= 1e-4 * max(1, max|ref|) in float32) before any optimization lands. The tolerance scales with the
  tensor because GPT-2's residual stream reaches ~3000, where one float32 ulp is already 2.4e-4 (DEVLOG, step 1.7).
  Block outputs also get a second check: our error against a float64 run of the same block must be at most 20x
  PyTorch's float32 error against it.
- Every optimization is measured: same machine, same prompt, same token count. Record it in BENCHMARKS.md.
- After every non-trivial bug, add an entry to DEVLOG.md: symptom, how the cause was found, fix, numbers before/after.

## How to work with me
- I want to understand and own every line. Work in small steps; explain the plan and the "why" before writing code.
- Prefer clear code first, then optimize with profiling (perf / VTune) evidence, not guesses.
- Keep commits small, with messages that say what changed and why.

## Layout (target)
```
CMakeLists.txt
src/        safetensors.*  tensor.*  ops.*  model.*  tokenizer.*  sampler.*  main.cpp
src/server/ http server, request queue, batching
tests/      GoogleTest unit tests (ops, layers, tokenizer, end-to-end logits)
tools/      export_reference.py  compare.py  bench.py  load_test.py
BENCHMARKS.md  DEVLOG.md  README.md
.github/workflows/ci.yml   build + tests on every push
```

## Build and test
- C++20, CMake, Release builds with `-O3 -march=native` for benchmarks (keep a portable build for CI).
- `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`
- `ctest --test-dir build`
- Reference data: `python tools/export_reference.py` dumps weights info and per-layer activations for fixed prompts.

## Plan (4 weeks, ~15 h/week)
The detailed step list is in PLAN.md: read it at the start of every session and follow its workflow.
1. Correct forward pass: safetensors loader, embeddings, layernorm, causal attention (12 heads), MLP with GELU,
   softmax. Gate: logits for a fixed prompt match PyTorch within 1e-4 * max(1, max|ref|).
2. Text generation: byte-level BPE tokenizer (vocab.json + merges.txt), greedy/temperature/top-k sampling, KV-cache,
   naive single-thread baseline in BENCHMARKS.md. Gate: greedy output identical to Hugging Face; tokenizer matches HF
   on 1,000 test strings.
3. Speed: profile first; cache-friendly/tiled matmul, multithreading, AVX2/FMA, WikiText-2 perplexity evaluation,
   int8 weight quantization (per-row scales) measured for speed, memory and perplexity, comparison with PyTorch CPU
   and llama.cpp. Gate: at least 10x over the naive baseline.
4. Live server: OpenAI-compatible API (/v1/completions) with Server-Sent Events streaming, request queue, per-request KV-cache, batching, memory limits,
   NEON port with scalar fallback, Docker, deploy to a cloud ARM VM, load test (1/4/16 users, throughput, p99).
   Gate: public link works; README has architecture, benchmark table and demo.
If behind schedule, cut in this order: batching, int8, llama.cpp comparison. Never cut correctness, measurements,
perplexity evaluation or the live link.

## Status
Week 1 in progress: 1.1 done (CMake + GoogleTest + CI with ASan/UBSan), 1.2 done (pinned PyTorch reference exporter, real checkpoint layout in DEVLOG), 1.3 done (safetensors loader with strict validation; real-file tests skip in CI until 1.6), 1.4 done (row-major Tensor/View/ConstView; Tensor is move-only, views only from lvalues), 1.5 done (naive matmul/matmul_bt, add/bias, LayerNorm, softmax, tanh GELU; all within 1e-5 of PyTorch), 1.6 done (embeddings match PyTorch exactly; CI generates reference data once, caches it, and fails if reference tests would skip), 1.7 done (one transformer block, every stage checked in order; tolerance now 1e-4 * max(1, max|ref|) plus a float64 check within 20x of PyTorch's error, worst 8.1x; reference made bit-reproducible across CPUs with MKL_CBWR + ATEN_CPU_CAPABILITY + 1 thread). Next: 1.8 full model.
