// GPT-2 model pieces: configuration, per-layer weights and the transformer block.
#pragma once

#include <cstddef>

#include "safetensors.hpp"
#include "tensor.hpp"

namespace bm {

// GPT-2 small. A test checks these against models/gpt2/config.json.
struct Gpt2Config {
    std::size_t n_vocab = 50257;
    std::size_t n_ctx = 1024;  // maximum sequence length (rows of wpe)
    std::size_t n_embd = 768;  // model width D
    std::size_t n_head = 12;
    std::size_t n_layer = 12;
    float ln_eps = 1e-5f;

    std::size_t head_dim() const { return n_embd / n_head; }  // 64
    std::size_t n_inner() const { return 4 * n_embd; }       // MLP hidden width, 3072
};

// One block's weights, as views into a loaded checkpoint (no copies). The SafeTensors object must outlive them.
// GPT-2's Conv1D layers store weights as [in, out], so `x @ w` needs no transpose.
struct BlockWeights {
    ConstView ln1_g, ln1_b;        // ln_1: [D]
    ConstView attn_w, attn_b;      // attn.c_attn: [D, 3D], [3D]   (q | k | v)
    ConstView proj_w, proj_b;      // attn.c_proj: [D, D], [D]
    ConstView ln2_g, ln2_b;        // ln_2: [D]
    ConstView fc_w, fc_b;          // mlp.c_fc: [D, 4D], [4D]
    ConstView fc_proj_w, fc_proj_b;  // mlp.c_proj: [4D, D], [D]
};

// Looks up "h.{layer}.ln_1.weight" etc. Throws LoadError if a tensor is missing, std::invalid_argument
// (naming the tensor) if its shape does not match the config.
BlockWeights block_weights(const SafeTensors& st, std::size_t layer, const Gpt2Config& cfg = {});

// Every intermediate of one block, for a sequence of T tokens. Allocated once; the block itself never allocates.
// Keeping them (instead of temporaries) is also what lets the tests compare every stage against PyTorch.
struct BlockScratch {
    explicit BlockScratch(std::size_t T, const Gpt2Config& cfg = {});

    Tensor ln1;       // [T, D]      ln_1(x)
    Tensor qkv;       // [T, 3D]     ln1 @ c_attn + bias
    Tensor q, k, v;   // [H, T, Dh]  split per head
    Tensor probs;     // [H, T, T]   softmax(mask(q k^T / sqrt(Dh)))
    Tensor heads;     // [H, T, Dh]  probs @ v, per head
    Tensor merged;    // [T, D]      heads merged back
    Tensor attn_out;  // [T, D]      merged @ c_proj + bias
    Tensor ln2;       // [T, D]      ln_2(x + attn_out)
    Tensor fc;        // [T, 4D]     gelu(ln2 @ c_fc + bias)
    Tensor mlp_out;   // [T, D]      fc @ c_proj + bias
};

// One pre-norm transformer block, in place on x [T, D]:
//     x = x + attn(ln_1(x))
//     x = x + mlp(ln_2(x))
// with causal multi-head self-attention. Intermediates are left in `s`.
void transformer_block(const BlockWeights& w, View x, BlockScratch& s, const Gpt2Config& cfg = {});

}  // namespace bm
