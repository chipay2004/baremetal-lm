#include "ops.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace bm {

namespace detail {

void check_same_shape(const char* op, const char* name, const Shape& actual, const Shape& expected) {
    if (actual != expected) {
        throw std::invalid_argument(std::string(op) + ": " + name + " has shape " + to_string(actual) + ", expected " +
                                    to_string(expected));
    }
}

}  // namespace detail

namespace {

void check_rank(const char* op, const char* name, const Shape& shape, std::size_t rank) {
    if (shape.rank() != rank) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must have rank " + std::to_string(rank) +
                                    ", got shape " + to_string(shape));
    }
}

// True if [a, a + na) and [b, b + nb) share memory. std::less gives a total order even across unrelated arrays.
bool overlaps(const float* a, std::size_t na, const float* b, std::size_t nb) {
    if (na == 0 || nb == 0) return false;
    const std::less<const float*> lt;
    return lt(a, b + nb) && lt(b, a + na);
}

void check_no_overlap(const char* op, ConstView out, ConstView in, const char* in_name) {
    if (overlaps(out.data(), out.numel(), in.data(), in.numel())) {
        throw std::invalid_argument(std::string(op) + ": out must not overlap " + in_name);
    }
}

}  // namespace

void embedding(ConstView wte, ConstView wpe, std::span<const std::int32_t> tokens, View out) {
    check_rank("embedding", "wte", wte.shape(), 2);
    check_rank("embedding", "wpe", wpe.shape(), 2);
    const std::size_t V = wte.shape()[0], D = wte.shape()[1], P = wpe.shape()[0], T = tokens.size();
    if (wpe.shape()[1] != D) {
        throw std::invalid_argument("embedding: wte is " + to_string(wte.shape()) + " but wpe is " +
                                    to_string(wpe.shape()) + " (different widths)");
    }
    if (T > P) {
        throw std::invalid_argument("embedding: " + std::to_string(T) + " tokens exceed the context length " +
                                    std::to_string(P));
    }
    detail::check_same_shape("embedding", "out", out.shape(), Shape{T, D});
    // Validate every id before writing anything, so a bad id leaves `out` untouched.
    for (std::size_t t = 0; t < T; ++t) {
        if (tokens[t] < 0 || static_cast<std::size_t>(tokens[t]) >= V) {
            throw std::invalid_argument("embedding: token " + std::to_string(tokens[t]) + " at position " +
                                        std::to_string(t) + " is out of range [0, " + std::to_string(V) + ")");
        }
    }

    for (std::size_t t = 0; t < T; ++t) {
        const float* tok = wte.data() + static_cast<std::size_t>(tokens[t]) * D;  // row tokens[t] of wte
        const float* pos = wpe.data() + t * D;                                     // row t of wpe
        float* dst = out.data() + t * D;
        for (std::size_t d = 0; d < D; ++d) dst[d] = tok[d] + pos[d];
    }
}

void matmul(ConstView a, ConstView b, View out) {
    check_rank("matmul", "a", a.shape(), 2);
    check_rank("matmul", "b", b.shape(), 2);
    const std::size_t M = a.shape()[0], K = a.shape()[1], N = b.shape()[1];
    if (b.shape()[0] != K) {
        throw std::invalid_argument("matmul: inner dimensions differ: a is " + to_string(a.shape()) + ", b is " +
                                    to_string(b.shape()));
    }
    detail::check_same_shape("matmul", "out", out.shape(), Shape{M, N});
    check_no_overlap("matmul", out, a, "a");
    check_no_overlap("matmul", out, b, "b");

    const float* A = a.data();
    const float* B = b.data();
    float* C = out.data();
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) sum += A[i * K + k] * B[k * N + j];  // B walks a column: strided
            C[i * N + j] = sum;
        }
    }
}

void matmul_bt(ConstView a, ConstView b, View out) {
    check_rank("matmul_bt", "a", a.shape(), 2);
    check_rank("matmul_bt", "b", b.shape(), 2);
    const std::size_t M = a.shape()[0], K = a.shape()[1], N = b.shape()[0];
    if (b.shape()[1] != K) {
        throw std::invalid_argument("matmul_bt: inner dimensions differ: a is " + to_string(a.shape()) + ", b is " +
                                    to_string(b.shape()) + " (b is used transposed)");
    }
    detail::check_same_shape("matmul_bt", "out", out.shape(), Shape{M, N});
    check_no_overlap("matmul_bt", out, a, "a");
    check_no_overlap("matmul_bt", out, b, "b");

    const float* A = a.data();
    const float* B = b.data();
    float* C = out.data();
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) sum += A[i * K + k] * B[j * K + k];  // both rows: contiguous
            C[i * N + j] = sum;
        }
    }
}

void add_bias(View x, ConstView bias) {
    check_rank("add_bias", "x", x.shape(), 2);
    const std::size_t M = x.shape()[0], N = x.shape()[1];
    detail::check_same_shape("add_bias", "bias", bias.shape(), Shape{N});

    float* X = x.data();
    const float* B = bias.data();
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j) X[i * N + j] += B[j];
}

void add(ConstView a, ConstView b, View out) {
    detail::check_same_shape("add", "b", b.shape(), a.shape());
    detail::check_same_shape("add", "out", out.shape(), a.shape());

    const float* A = a.data();
    const float* B = b.data();
    float* C = out.data();
    const std::size_t n = a.numel();
    for (std::size_t i = 0; i < n; ++i) C[i] = A[i] + B[i];  // reads index i before writing it: in place is safe
}

void layernorm(ConstView x, ConstView gamma, ConstView beta, float eps, View out) {
    check_rank("layernorm", "x", x.shape(), 2);
    const std::size_t M = x.shape()[0], N = x.shape()[1];
    detail::check_same_shape("layernorm", "gamma", gamma.shape(), Shape{N});
    detail::check_same_shape("layernorm", "beta", beta.shape(), Shape{N});
    detail::check_same_shape("layernorm", "out", out.shape(), x.shape());
    if (N == 0) return;

    const float* G = gamma.data();
    const float* Bt = beta.data();
    for (std::size_t i = 0; i < M; ++i) {
        const float* row = x.data() + i * N;
        float* dst = out.data() + i * N;

        // Two passes: mean first, then the variance around it. More stable than E[x^2] - E[x]^2, which
        // subtracts two large, nearly equal numbers when the mean is large compared with the spread.
        float mean = 0.0f;
        for (std::size_t j = 0; j < N; ++j) mean += row[j];
        mean /= static_cast<float>(N);

        float var = 0.0f;
        for (std::size_t j = 0; j < N; ++j) {
            const float d = row[j] - mean;
            var += d * d;
        }
        var /= static_cast<float>(N);  // biased variance, as PyTorch's LayerNorm

        const float inv_std = 1.0f / std::sqrt(var + eps);
        for (std::size_t j = 0; j < N; ++j) dst[j] = (row[j] - mean) * inv_std * G[j] + Bt[j];
    }
}

void softmax(ConstView x, View out) {
    check_rank("softmax", "x", x.shape(), 2);
    const std::size_t M = x.shape()[0], N = x.shape()[1];
    detail::check_same_shape("softmax", "out", out.shape(), x.shape());
    if (N == 0) return;

    for (std::size_t i = 0; i < M; ++i) {
        const float* row = x.data() + i * N;
        float* dst = out.data() + i * N;

        float max = -std::numeric_limits<float>::infinity();
        for (std::size_t j = 0; j < N; ++j) max = std::fmax(max, row[j]);
        // Every entry masked: max is -inf and x - max would be -inf - (-inf) = NaN. Never happens in the causal
        // attention (the diagonal is always kept), but the behavior must be defined.
        if (max == -std::numeric_limits<float>::infinity()) {
            throw std::invalid_argument("softmax: row " + std::to_string(i) + " is entirely -inf");
        }

        float sum = 0.0f;
        for (std::size_t j = 0; j < N; ++j) {
            const float e = std::exp(row[j] - max);  // <= 1, so no overflow; exp(-inf) = 0 exactly
            dst[j] = e;
            sum += e;
        }
        for (std::size_t j = 0; j < N; ++j) dst[j] /= sum;  // sum >= 1 (the max term contributes exp(0))
    }
}

void split_heads(ConstView qkv, std::size_t n_head, View q, View k, View v) {
    check_rank("split_heads", "qkv", qkv.shape(), 2);
    const std::size_t T = qkv.shape()[0], width = qkv.shape()[1];
    if (n_head == 0 || width % (3 * n_head) != 0) {
        throw std::invalid_argument("split_heads: qkv width " + std::to_string(width) + " is not 3 * n_head (" +
                                    std::to_string(n_head) + ") * head_dim");
    }
    const std::size_t D = width / 3, Dh = D / n_head;  // D = model width (768), Dh = head width (64)
    const Shape head_shape{n_head, T, Dh};
    detail::check_same_shape("split_heads", "q", q.shape(), head_shape);
    detail::check_same_shape("split_heads", "k", k.shape(), head_shape);
    detail::check_same_shape("split_heads", "v", v.shape(), head_shape);

    float* dst[3] = {q.data(), k.data(), v.data()};
    for (std::size_t part = 0; part < 3; ++part) {  // q, k, v: column blocks [0, D), [D, 2D), [2D, 3D)
        for (std::size_t h = 0; h < n_head; ++h) {
            for (std::size_t t = 0; t < T; ++t) {
                const float* src = qkv.data() + t * width + part * D + h * Dh;  // qkv[t][part*D + h*Dh ...]
                float* out = dst[part] + (h * T + t) * Dh;                       // dst[h][t][...]
                for (std::size_t d = 0; d < Dh; ++d) out[d] = src[d];
            }
        }
    }
}

void merge_heads(ConstView heads, View out) {
    check_rank("merge_heads", "heads", heads.shape(), 3);
    const std::size_t H = heads.shape()[0], T = heads.shape()[1], Dh = heads.shape()[2];
    detail::check_same_shape("merge_heads", "out", out.shape(), Shape{T, H * Dh});
    check_no_overlap("merge_heads", out, heads, "heads");

    for (std::size_t h = 0; h < H; ++h) {
        for (std::size_t t = 0; t < T; ++t) {
            const float* src = heads.data() + (h * T + t) * Dh;  // heads[h][t][...]
            float* dst = out.data() + t * (H * Dh) + h * Dh;     // out[t][h*Dh ...]
            for (std::size_t d = 0; d < Dh; ++d) dst[d] = src[d];
        }
    }
}

void scale(View x, float s) {
    float* X = x.data();
    const std::size_t n = x.numel();
    for (std::size_t i = 0; i < n; ++i) X[i] *= s;
}

void causal_mask(View scores) {
    check_rank("causal_mask", "scores", scores.shape(), 2);
    const std::size_t T = scores.shape()[0];
    if (scores.shape()[1] != T) {
        throw std::invalid_argument("causal_mask: scores must be square, got " + to_string(scores.shape()));
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < T; ++i)
        for (std::size_t j = i + 1; j < T; ++j) scores.data()[i * T + j] = neg_inf;
}

}  // namespace bm
