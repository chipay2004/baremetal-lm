#include "model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "ops.hpp"

namespace bm {

namespace {

ConstView weight(const SafeTensors& st, const std::string& name, const Shape& expected) {
    const Tensor& t = st.get(name);  // throws LoadError if missing
    detail::check_same_shape("block_weights", name.c_str(), t.shape(), expected);
    return t.view();
}

}  // namespace

BlockWeights block_weights(const SafeTensors& st, std::size_t layer, const Gpt2Config& cfg) {
    const std::string p = "h." + std::to_string(layer) + ".";
    const std::size_t D = cfg.n_embd, I = cfg.n_inner();
    return BlockWeights{
        .ln1_g = weight(st, p + "ln_1.weight", Shape{D}),
        .ln1_b = weight(st, p + "ln_1.bias", Shape{D}),
        .attn_w = weight(st, p + "attn.c_attn.weight", Shape{D, 3 * D}),
        .attn_b = weight(st, p + "attn.c_attn.bias", Shape{3 * D}),
        .proj_w = weight(st, p + "attn.c_proj.weight", Shape{D, D}),
        .proj_b = weight(st, p + "attn.c_proj.bias", Shape{D}),
        .ln2_g = weight(st, p + "ln_2.weight", Shape{D}),
        .ln2_b = weight(st, p + "ln_2.bias", Shape{D}),
        .fc_w = weight(st, p + "mlp.c_fc.weight", Shape{D, I}),
        .fc_b = weight(st, p + "mlp.c_fc.bias", Shape{I}),
        .fc_proj_w = weight(st, p + "mlp.c_proj.weight", Shape{I, D}),
        .fc_proj_b = weight(st, p + "mlp.c_proj.bias", Shape{D}),
    };
}

BlockScratch::BlockScratch(std::size_t T, const Gpt2Config& cfg)
    : ln1(Shape{T, cfg.n_embd}),
      qkv(Shape{T, 3 * cfg.n_embd}),
      q(Shape{cfg.n_head, T, cfg.head_dim()}),
      k(Shape{cfg.n_head, T, cfg.head_dim()}),
      v(Shape{cfg.n_head, T, cfg.head_dim()}),
      probs(Shape{cfg.n_head, T, T}),
      heads(Shape{cfg.n_head, T, cfg.head_dim()}),
      merged(Shape{T, cfg.n_embd}),
      attn_out(Shape{T, cfg.n_embd}),
      ln2(Shape{T, cfg.n_embd}),
      fc(Shape{T, cfg.n_inner()}),
      mlp_out(Shape{T, cfg.n_embd}) {}

void transformer_block(const BlockWeights& w, View x, BlockScratch& s, const Gpt2Config& cfg) {
    detail::check_same_shape("transformer_block", "scratch.ln1", s.ln1.shape(), x.shape());  // T must match

    // --- Attention: x = x + c_proj(merge(softmax(mask(q k^T / sqrt(Dh))) v)) ---
    layernorm(x, w.ln1_g, w.ln1_b, cfg.ln_eps, s.ln1);
    matmul(s.ln1, w.attn_w, s.qkv);
    add_bias(s.qkv, w.attn_b);
    split_heads(s.qkv, cfg.n_head, s.q, s.k, s.v);

    // 1 / sqrt(64) = 0.125 exactly. HF divides by 8.0; multiplying by a power of two gives identical bits.
    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
    for (std::size_t h = 0; h < cfg.n_head; ++h) {
        View scores = s.probs[h];                // [T, T], becomes the probabilities in place
        matmul_bt(s.q[h], s.k[h], scores);       // scores[i][j] = q_i . k_j
        scale(scores, inv_sqrt_dh);
        causal_mask(scores);                     // j > i -> -inf
        softmax(scores, scores);                 // -inf -> exactly 0
        matmul(scores, s.v[h], s.heads[h]);      // [T, T] @ [T, Dh] -> [T, Dh]
    }
    merge_heads(s.heads, s.merged);
    matmul(s.merged, w.proj_w, s.attn_out);
    add_bias(s.attn_out, w.proj_b);
    add(x, s.attn_out, x);  // residual

    // --- MLP: x = x + c_proj(gelu(c_fc(ln_2(x)))) ---
    layernorm(x, w.ln2_g, w.ln2_b, cfg.ln_eps, s.ln2);
    matmul(s.ln2, w.fc_w, s.fc);
    add_bias(s.fc, w.fc_b);
    gelu(s.fc, s.fc);
    matmul(s.fc, w.fc_proj_w, s.mlp_out);
    add_bias(s.mlp_out, w.fc_proj_b);
    add(x, s.mlp_out, x);  // residual
}

}  // namespace bm
