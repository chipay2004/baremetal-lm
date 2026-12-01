#include <cmath>      // std::tanh
#include <cstddef>    // std::size_t
#include <numbers>    // std::numbers::sqrt2_v, inv_sqrtpi_v
#include <sstream>    // std::ostringstream
#include <stdexcept>  // std::invalid_argument

#include "ops.hpp"

namespace bm {

// gelu(x) = 0.5 * x * (1 + tanh( sqrt(2 / pi) * (x + 0.044715 * x^3) )), the tanh approximation GPT-2 uses.
void gelu(ConstView x, View out)
{
    if (x.shape() != out.shape())
    {
        std::ostringstream msg;
        msg << "gelu: shape mismatch, x is " << x.shape() << " but out is " << out.shape();
        throw std::invalid_argument(msg.str());
    }

    // sqrt(2 / pi) = sqrt(2) * (1 / sqrt(pi)), as float constants: no double math inside the loop.
    constexpr float kSqrt2OverPi = std::numbers::sqrt2_v<float> * std::numbers::inv_sqrtpi_v<float>;
    constexpr float kCubic = 0.044715f;

    const float* in = x.data();
    float* dst = out.data();
    const std::size_t n = x.numel();
    for (std::size_t i = 0; i < n; i++)
    {
        const float v = in[i];  // read before writing dst[i]: safe when out is the same memory as x
        const float inner = kSqrt2OverPi * (v + kCubic * v * v * v);
        dst[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

}  // namespace bm
