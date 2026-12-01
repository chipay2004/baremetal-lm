#include "ops.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "reference_data.hpp"

using bm::Shape;
using bm::Tensor;

namespace {

std::vector<float> values(const Tensor& t) { return {t.data(), t.data() + t.numel()}; }

template <class F>
void expect_invalid_argument(F&& f, const std::string& needle) {
    try {
        f();
        FAIL() << "expected std::invalid_argument containing \"" << needle << "\"";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
            << "message: " << e.what() << "\nexpected to contain: " << needle;
    }
}

// vocab 4, context 3, width 2. Values chosen so every sum is exact.
const Tensor kWte(Shape{4, 2}, {0, 1, 10, 11, 20, 21, 30, 31});
const Tensor kWpe(Shape{3, 2}, {0.5f, 0.25f, 1.5f, 1.25f, 2.5f, 2.25f});

// ---------------------------------------------------------------------------------------------
// Synthetic
// ---------------------------------------------------------------------------------------------

TEST(Embedding, HandComputed) {
    const std::vector<std::int32_t> tokens = {2, 0};
    Tensor out(Shape{2, 2});
    bm::embedding(kWte, kWpe, tokens, out);
    // position 0: wte[2] + wpe[0] = (20, 21) + (0.5, 0.25); position 1: wte[0] + wpe[1] = (0, 1) + (1.5, 1.25)
    EXPECT_EQ(values(out), (std::vector<float>{20.5f, 21.25f, 1.5f, 2.25f}));
}

TEST(Embedding, RepeatedTokenDiffersOnlyByPosition) {
    const std::vector<std::int32_t> tokens = {3, 3, 3};
    Tensor out(Shape{3, 2});
    bm::embedding(kWte, kWpe, tokens, out);
    EXPECT_EQ(values(out), (std::vector<float>{30.5f, 31.25f, 31.5f, 32.25f, 32.5f, 33.25f}));
}

TEST(Embedding, EmptySequence) {
    Tensor out(Shape{0, 2});
    EXPECT_NO_THROW(bm::embedding(kWte, kWpe, std::vector<std::int32_t>{}, out));
}

TEST(Embedding, TokenOutOfRangeThrows) {
    Tensor out(Shape{2, 2});
    expect_invalid_argument([&] { bm::embedding(kWte, kWpe, std::vector<std::int32_t>{1, 4}, out); },
                            "embedding: token 4 at position 1 is out of range [0, 4)");
    expect_invalid_argument([&] { bm::embedding(kWte, kWpe, std::vector<std::int32_t>{-1, 0}, out); },
                            "embedding: token -1 at position 0 is out of range [0, 4)");
}

TEST(Embedding, BadTokenLeavesOutputUntouched) {
    Tensor out(Shape{2, 2}, {7, 7, 7, 7});
    EXPECT_THROW(bm::embedding(kWte, kWpe, std::vector<std::int32_t>{1, 9}, out), std::invalid_argument);
    EXPECT_EQ(values(out), (std::vector<float>{7, 7, 7, 7}));
}

TEST(Embedding, TooManyTokensThrows) {
    Tensor out(Shape{4, 2});
    expect_invalid_argument([&] { bm::embedding(kWte, kWpe, std::vector<std::int32_t>{0, 1, 2, 3}, out); },
                            "embedding: 4 tokens exceed the context length 3");
}

TEST(Embedding, ShapeErrors) {
    Tensor out(Shape{2, 3});
    expect_invalid_argument([&] { bm::embedding(kWte, kWpe, std::vector<std::int32_t>{0, 1}, out); },
                            "embedding: out has shape [2, 3], expected [2, 2]");
    const Tensor wide_wpe(Shape{3, 5});
    Tensor out2(Shape{2, 2});
    expect_invalid_argument([&] { bm::embedding(kWte, wide_wpe, std::vector<std::int32_t>{0, 1}, out2); },
                            "different widths");
}

// ---------------------------------------------------------------------------------------------
// Against PyTorch: the real GPT-2 weights and reference/<prompt>/embeddings.bin
// ---------------------------------------------------------------------------------------------

TEST(Embedding, MatchesReference) {
    BM_REQUIRE_REFERENCE();
    const bm::SafeTensors& w = bm::ref::gpt2();
    for (const std::string& prompt : bm::ref::prompts()) {
        SCOPED_TRACE(prompt);
        const std::vector<std::int32_t> ids = bm::ref::token_ids(prompt);
        const Tensor expected = bm::ref::load(prompt, "embeddings");

        Tensor out(Shape{ids.size(), 768});
        bm::embedding(w.get("wte.weight"), w.get("wpe.weight"), ids, out);

        const double diff = bm::ref::max_abs_diff(out, expected);
        EXPECT_LE(diff, 1e-5) << ids.size() << " tokens";
        std::ostringstream os;
        os << std::scientific << diff;
        RecordProperty(prompt + "_max_abs_diff", os.str());
    }
}

}  // namespace
