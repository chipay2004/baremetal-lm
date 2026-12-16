// Access to the PyTorch reference data written by tools/export_reference.py:
//   models/gpt2/model.safetensors, reference/index.json, reference/weights_summary.json, reference/<prompt>/<name>.bin
//
// Tests that need it start with BM_REQUIRE_REFERENCE() (in SetUp() or the test body). When the data is missing:
//   - locally: the test is Skipped (convenient before running the export script);
//   - with BAREMETAL_REQUIRE_REFERENCE=1 (set in CI): the test FAILS, so a green CI proves the comparison ran.
#pragma once

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "safetensors.hpp"
#include "tensor.hpp"

namespace bm::ref {

std::filesystem::path source_dir();
std::filesystem::path model_path();  // models/gpt2/model.safetensors

bool reference_available();
bool reference_required();  // BAREMETAL_REQUIRE_REFERENCE=1
std::string missing_reference_message();

const nlohmann::json& index();            // reference/index.json
const nlohmann::json& weights_summary();  // reference/weights_summary.json ["tensors"]
std::vector<std::string> prompts();       // as listed in index.json
std::vector<std::int32_t> token_ids(const std::string& prompt);
// A float32 tensor (dtype F32). Checks the dtype in index.json and the file size against the shape.
Tensor load(const std::string& prompt, const std::string& name);

// A float64 tensor (dtype F64): the block_XX.f64 outputs, i.e. the exact answer for the float32 input.
// Our Tensor is float32 only, so this is a plain vector plus shape.
struct Float64Reference {
    Shape shape;
    std::vector<double> data;
};
Float64Reference load_f64(const std::string& prompt, const std::string& name);

const SafeTensors& gpt2();  // loaded once per test process (550 MB)

double max_abs_diff(ConstView a, ConstView b);                // throws if the shapes differ
double max_abs_diff(ConstView a, const Float64Reference& b);  // throws if the shapes differ

// The project's comparison rule (CLAUDE.md): max |ours - ref| <= 1e-4 * max(1, max |ref|).
// For tensors with values up to 1 this is an absolute 1e-4. It only grows where the values themselves are large
// (the residual stream reaches ~3000, where one float32 ulp is already 2.4e-4).
inline constexpr double kTolerance = 1e-4;
double tolerance(ConstView reference);

// Second check for block outputs: our error against float64 may be at most this many times PyTorch's float32 error
// against float64. Measured worst case with the naive matmul: see DEVLOG (step 1.7).
inline constexpr double kMaxErrorRatioVsPytorch = 20.0;

}  // namespace bm::ref

#define BM_REQUIRE_REFERENCE()                                                 \
    do {                                                                       \
        if (!::bm::ref::reference_available()) {                               \
            if (::bm::ref::reference_required()) {                             \
                FAIL() << ::bm::ref::missing_reference_message();              \
            } else {                                                           \
                GTEST_SKIP() << ::bm::ref::missing_reference_message();        \
            }                                                                  \
        }                                                                      \
    } while (0)
