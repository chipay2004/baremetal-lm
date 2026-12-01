# baremetal-lm

A from-scratch LLM inference engine in C++ (starting with GPT-2 small) — no PyTorch, no ML libraries — optimized with threads, SIMD and int8, and served as a live streaming HTTP API.

> 🚧 Work in progress (started December 2026).

## Roadmap
- [ ] **Correct:** safetensors loader + full forward pass, every layer validated against PyTorch (max abs diff < 1e-4)
- [ ] **Generates text:** byte-level BPE tokenizer, sampling, KV-cache
- [ ] **Fast:** profiling, cache-friendly matmul, multithreading, AVX2/FMA, int8 quantization; compared with PyTorch CPU and llama.cpp
- [ ] **Live:** streaming HTTP server (SSE), concurrent requests, ARM/NEON port, deployed to a cloud VM and load-tested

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
