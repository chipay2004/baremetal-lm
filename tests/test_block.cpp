#include "model.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "reference_data.hpp"

using bm::ConstView;
using bm::Shape;
using bm::Tensor;

namespace {


std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2e", v);
    return buf;
}

// ---------------------------------------------------------------------------------------------
// Config and weight loading
// ---------------------------------------------------------------------------------------------

TEST(Gpt2Config, MatchesConfigJson) {
    BM_REQUIRE_REFERENCE();
    std::ifstream in(bm::ref::source_dir() / "models/gpt2/config.json");
    ASSERT_TRUE(in) << "missing models/gpt2/config.json";
    const nlohmann::json j = nlohmann::json::parse(in);
    const bm::Gpt2Config cfg;
    EXPECT_EQ(j["vocab_size"].get<std::size_t>(), cfg.n_vocab);
    EXPECT_EQ(j["n_positions"].get<std::size_t>(), cfg.n_ctx);
    EXPECT_EQ(j["n_embd"].get<std::size_t>(), cfg.n_embd);
    EXPECT_EQ(j["n_head"].get<std::size_t>(), cfg.n_head);
    EXPECT_EQ(j["n_layer"].get<std::size_t>(), cfg.n_layer);
    EXPECT_FLOAT_EQ(j["layer_norm_epsilon"].get<float>(), cfg.ln_eps);
    EXPECT_EQ(j["activation_function"], "gelu_new");  // the tanh GELU we implement
    EXPECT_TRUE(!j.contains("n_inner") || j["n_inner"].is_null());  // -> 4 * n_embd
    // Attention variants we do not implement must be off (absent means the default, false).
    EXPECT_FALSE(j.value("scale_attn_by_inverse_layer_idx", false));
    EXPECT_FALSE(j.value("reorder_and_upcast_attn", false));
    EXPECT_TRUE(j.value("scale_attn_weights", true));  // divide scores by sqrt(head_dim)
}

// Writes a safetensors file with one tiny layer's tensors, all zero. `override` changes one tensor's shape.
std::filesystem::path write_tiny_layer(const bm::Gpt2Config& cfg, const std::string& override_name,
                                       const std::vector<std::size_t>& override_shape) {
    const std::size_t D = cfg.n_embd, I = cfg.n_inner();
    std::vector<std::pair<std::string, std::vector<std::size_t>>> tensors = {
        {"h.0.ln_1.weight", {D}},          {"h.0.ln_1.bias", {D}},
        {"h.0.attn.c_attn.weight", {D, 3 * D}}, {"h.0.attn.c_attn.bias", {3 * D}},
        {"h.0.attn.c_proj.weight", {D, D}},     {"h.0.attn.c_proj.bias", {D}},
        {"h.0.ln_2.weight", {D}},          {"h.0.ln_2.bias", {D}},
        {"h.0.mlp.c_fc.weight", {D, I}},   {"h.0.mlp.c_fc.bias", {I}},
        {"h.0.mlp.c_proj.weight", {I, D}}, {"h.0.mlp.c_proj.bias", {D}},
    };
    nlohmann::json header = nlohmann::json::object();
    std::size_t offset = 0;
    for (auto& [name, shape] : tensors) {
        if (name == override_name) shape = override_shape;
        std::size_t n = 1;
        for (std::size_t d : shape) n *= d;
        header[name] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {offset, offset + 4 * n}}};
        offset += 4 * n;
    }
    const std::string h = header.dump();
    std::string bytes;
    for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<char>((h.size() >> (8 * i)) & 0xff));
    bytes += h + std::string(offset, '\0');

    const auto path = std::filesystem::temp_directory_path() / "baremetal_block_weights_test.safetensors";
    std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

TEST(BlockWeights, ShapeMismatchNamesTheTensor) {
    bm::Gpt2Config tiny;
    tiny.n_embd = 4;
    tiny.n_head = 2;
    {
        const auto st = bm::SafeTensors::load(write_tiny_layer(tiny, "", {}));
        EXPECT_NO_THROW(bm::block_weights(st, 0, tiny));
        EXPECT_THROW(bm::block_weights(st, 1, tiny), bm::LoadError);  // no layer 1 in the file
    }
    const auto st = bm::SafeTensors::load(write_tiny_layer(tiny, "h.0.attn.c_attn.weight", {12, 4}));  // transposed
    try {
        bm::block_weights(st, 0, tiny);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "block_weights: h.0.attn.c_attn.weight has shape [12, 4], expected [4, 12]");
    }
}

// ---------------------------------------------------------------------------------------------
// Block 0 against PyTorch, stage by stage
// ---------------------------------------------------------------------------------------------

struct Stage {
    const char* reference_name;  // in reference/<prompt>/
    ConstView ours;
};

TEST(Block0, EveryStageMatchesReference) {
    BM_REQUIRE_REFERENCE();
    const bm::BlockWeights w = bm::block_weights(bm::ref::gpt2(), 0);

    for (const std::string& prompt : bm::ref::prompts()) {
        SCOPED_TRACE(prompt);
        // Input: PyTorch's embedding output, so this test isolates the block.
        Tensor x = bm::ref::load(prompt, "embeddings");
        const std::size_t T = x.shape()[0];
        bm::BlockScratch s(T);
        bm::transformer_block(w, x, s);

        // In computation order: the first stage over tolerance is where the bug is.
        const std::vector<Stage> stages = {
            {"block_00.ln_1", s.ln1},         {"block_00.qkv", s.qkv},
            {"block_00.q", s.q},              {"block_00.k", s.k},
            {"block_00.v", s.v},              {"block_00.attn_probs", s.probs},
            {"block_00.attn_merged", s.merged}, {"block_00.attn", s.attn_out},
            {"block_00.ln_2", s.ln2},         {"block_00.mlp", s.mlp_out},
            {"block_00", x},
        };
        std::cout << "[   info   ] block 0, prompt '" << prompt << "' (" << T
                  << " tokens): stage, max abs diff, tolerance 1e-4 * max(1, max|ref|)\n";
        std::string first_divergence;
        for (const Stage& stage : stages) {
            const Tensor expected = bm::ref::load(prompt, stage.reference_name);
            const double diff = bm::ref::max_abs_diff(stage.ours, expected);
            const double tol = bm::ref::tolerance(expected);
            const std::string name = stage.reference_name;
            std::cout << "[   info   ]   " << name << std::string(22 - name.size(), ' ') << sci(diff) << "  "
                      << sci(tol) << (diff > tol ? "   <-- over" : "") << "\n";
            if (diff > tol && first_divergence.empty()) first_divergence = name;
            RecordProperty(prompt + "." + name, sci(diff));
        }
        EXPECT_TRUE(first_divergence.empty()) << "first divergence at " << first_divergence;

        // Masked (future) positions must be exactly 0, not just small.
        for (std::size_t h = 0; h < s.probs.shape()[0]; ++h)
            for (std::size_t i = 0; i < T; ++i)
                for (std::size_t j = i + 1; j < T; ++j) ASSERT_EQ(s.probs(h, i, j), 0.0f) << h << "," << i << "," << j;
    }
}

// Every layer on its own: input block_{i-1} from PyTorch (embeddings for i = 0), output compared with block_i.
// Checks the wiring of all 12 layers' weights without accumulated error, so in step 1.8 a mismatch can be told
// apart from a bug in one layer. Two checks per layer:
//   1. |ours - torch32| within the project tolerance 1e-4 * max(1, max|ref|);
//   2. |ours - f64| at most kMaxErrorRatioVsPytorch times |torch32 - f64|, where f64 is the same block run in
//      float64 on the same input. Check 1 scales with the largest value in the tensor, so on its own it would let
//      a real error in the small elements through; check 2 says our rounding is in the same league as PyTorch's.
TEST(Blocks, EachBlockFromReferenceInput) {
    BM_REQUIRE_REFERENCE();
    const bm::Gpt2Config cfg;
    double worst_ratio = 0.0;
    for (const std::string& prompt : bm::ref::prompts()) {
        SCOPED_TRACE(prompt);
        std::cout << "[   info   ] prompt '" << prompt
                  << "': layer, |ours-torch32| / tolerance, |torch32-f64|, |ours-f64|, ratio\n";
        for (std::size_t layer = 0; layer < cfg.n_layer; ++layer) {
            char in_name[16], out_name[16], f64_name[24];
            std::snprintf(in_name, sizeof in_name, "block_%02zu", layer - 1);
            std::snprintf(out_name, sizeof out_name, "block_%02zu", layer);
            std::snprintf(f64_name, sizeof f64_name, "block_%02zu.f64", layer);
            Tensor x = bm::ref::load(prompt, layer == 0 ? "embeddings" : in_name);
            bm::BlockScratch s(x.shape()[0]);
            bm::transformer_block(bm::block_weights(bm::ref::gpt2(), layer), x, s);

            const Tensor torch32 = bm::ref::load(prompt, out_name);
            const bm::ref::Float64Reference f64 = bm::ref::load_f64(prompt, f64_name);
            const double diff = bm::ref::max_abs_diff(x, torch32);
            const double tol = bm::ref::tolerance(torch32);
            const double torch_err = bm::ref::max_abs_diff(torch32, f64);
            const double ours_err = bm::ref::max_abs_diff(x, f64);
            const double ratio = ours_err / torch_err;
            worst_ratio = std::max(worst_ratio, ratio);

            EXPECT_LE(diff, tol) << "layer " << layer << ": |ours - torch32| over tolerance";
            EXPECT_LE(ours_err, bm::ref::kMaxErrorRatioVsPytorch * torch_err)
                << "layer " << layer << ": our float32 error is " << ratio << "x PyTorch's";

            std::printf("[   info   ]   %2zu  %.2e / %.2e  %.2e  %.2e  %5.1fx\n", layer, diff, tol, torch_err, ours_err,
                        ratio);
            RecordProperty(prompt + "." + out_name, sci(diff));
            RecordProperty(prompt + "." + out_name + ".ratio_vs_pytorch", sci(ratio));
        }
    }
    std::printf("[   info   ] worst ratio |ours-f64| / |torch32-f64|: %.1fx (limit %.0fx)\n", worst_ratio,
                bm::ref::kMaxErrorRatioVsPytorch);
}

}  // namespace
