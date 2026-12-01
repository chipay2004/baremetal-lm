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
Tensor load(const std::string& prompt, const std::string& name);  // checks the file size against the shape

const SafeTensors& gpt2();  // loaded once per test process (550 MB)

double max_abs_diff(ConstView a, ConstView b);  // throws if the shapes differ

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
