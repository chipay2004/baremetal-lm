// Tensor operations for the GPT-2 forward pass. Naive, single-threaded, correct first (optimized in week 3).
//
// Conventions for every op:
//   - Inputs are ConstView, the output is a View allocated by the caller. Ops never allocate.
//     (Tensors convert to views implicitly, so ops can be called with Tensors directly.)
//   - Shapes are always checked (once per call, not per element): a mismatch throws std::invalid_argument
//     with the shapes in the message.
//   - Element-wise and row-wise ops may run in place (`out` is the same memory as an input).
//     matmul may not: every output element reads a whole row and column, so `out` must not overlap the inputs.
//   - Accumulation is in float, like PyTorch's float32 kernels.
#pragma once

#include <cstdint>
#include <span>

#include "tensor.hpp"

namespace bm {

namespace detail {
// Throws std::invalid_argument("<op>: <name> has shape [..], expected [..]") if actual != expected.
void check_same_shape(const char* op, const char* name, const Shape& actual, const Shape& expected);
}  // namespace detail

// Token + position embedding: out[t, :] = wte[tokens[t], :] + wpe[t, :] for t = 0 .. T-1.
// wte is [vocab, D], wpe is [context, D], out is [T, D]. Throws std::invalid_argument if a token id is outside
// [0, vocab) (naming its position) or if T exceeds the context length (the rows of wpe).
void embedding(ConstView wte, ConstView wpe, std::span<const std::int32_t> tokens, View out);

// out[M, N] = a[M, K] @ b[K, N]. GPT-2's Conv1D weights are stored [in, out] = [K, N], so x @ W directly.
void matmul(ConstView a, ConstView b, View out);

// out[M, N] = a[M, K] @ b[N, K]^T, without materializing the transpose.
// Used for attention scores (Q @ K^T) and for the logits (ln_f @ wte^T, wte is [vocab, d_model]).
void matmul_bt(ConstView a, ConstView b, View out);

// x[M, N] += bias[N] on every row (in place).
void add_bias(View x, ConstView bias);

// out = a + b, element-wise, same shape. `out` may be `a` or `b` (the residual connection).
void add(ConstView a, ConstView b, View out);

// Per row of x[M, N]: out = (x - mean) / sqrt(var + eps) * gamma + beta, with the biased variance (divide by N),
// as PyTorch's LayerNorm does. gamma and beta are [N]. GPT-2 uses eps = 1e-5.
void layernorm(ConstView x, ConstView gamma, ConstView beta, float eps, View out);

// Per row of x[M, N]: out = exp(x - max) / sum(exp(x - max)). Subtracting the row max keeps exp() from
// overflowing. -inf inputs give exactly 0 (this is how the causal mask is applied). A row that is entirely
// -inf has no defined softmax and throws std::invalid_argument naming the row.
void softmax(ConstView x, View out);

// GPT-2's GELU, tanh approximation ("gelu_new" in config.json), element-wise over any shape:
//     gelu(x) = 0.5 * x * (1 + tanh( sqrt(2 / pi) * (x + 0.044715 * x^3) ))
// `out` must have the same shape as `x` (otherwise std::invalid_argument); it may be the same memory as `x`.
// Implemented in gelu.cpp.
void gelu(ConstView x, View out);

// --- Attention helpers ---

// Splits qkv[T, 3*H*Dh] (the output of c_attn: columns are q | k | v) into per-head q, k, v, each [H, T, Dh]:
//     q[h][t][d] = qkv[t][h*Dh + d],  k from column offset H*Dh,  v from 2*H*Dh.
// This is the one place the memory layout changes ([T, H*Dh] -> [H, T, Dh]), so each head is contiguous.
void split_heads(ConstView qkv, std::size_t n_head, View q, View k, View v);

// The inverse layout change for the attention output: out[t][h*Dh + d] = heads[h][t][d]. heads [H, T, Dh], out [T, H*Dh].
void merge_heads(ConstView heads, View out);

// x *= s, element-wise, in place (any shape).
void scale(View x, float s);

// Causal mask for attention scores [T, T]: scores[i][j] = -inf for every j > i (a token cannot see later tokens).
// softmax then turns those entries into exactly 0.
void causal_mask(View scores);

}  // namespace bm
