#include "safetensors.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------------------------
// Helpers: build small safetensors files on disk
// ---------------------------------------------------------------------------------------------

// A fresh directory per test (named after the test, so parallel ctest runs do not collide).
class SafeTensorsFile : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / (std::string("baremetal_") + info->test_suite_name() + "_" + info->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }

    fs::path write_raw(const std::string& bytes) const {
        const fs::path p = dir_ / "model.safetensors";
        std::ofstream(p, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return p;
    }

    // Valid framing: 8-byte little-endian header length, header (+ `pad` trailing spaces, which the spec
    // allows), then the float data and any `extra` raw bytes.
    fs::path write(const std::string& header, const std::vector<float>& data = {}, std::size_t pad = 0,
                   const std::string& extra = "") const {
        const std::string padded = header + std::string(pad, ' ');
        std::string bytes;
        std::uint64_t len = padded.size();
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<char>((len >> (8 * i)) & 0xff));
        bytes += padded;
        std::string payload(data.size() * sizeof(float), '\0');
        if (!data.empty()) std::memcpy(payload.data(), data.data(), payload.size());
        return write_raw(bytes + payload + extra);
    }

    fs::path dir_;
};

// Expects LoadError whose message contains `needle` (so each test proves *which* check fired).
void expect_load_error(const fs::path& path, const std::string& needle) {
    try {
        bm::SafeTensors::load(path);
        FAIL() << "expected LoadError containing \"" << needle << "\"";
    } catch (const bm::LoadError& e) {
        EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
            << "message: " << e.what() << "\nexpected to contain: " << needle;
    }
}

// A tensor's elements as a vector, for readable EXPECT_EQ messages.
std::vector<float> values(const bm::Tensor& t) { return {t.data(), t.data() + t.numel()}; }

const std::string kTwoTensors =
    R"({"__metadata__":{"format":"pt"},)"
    R"("a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
    R"("b":{"dtype":"F32","shape":[4],"data_offsets":[24,40]}})";
const std::vector<float> kTwoTensorsData = {0, 1, 2, 3, 4, 5, 10.5f, -1, 1e-30f, 3.25f};

void expect_two_tensors(const bm::SafeTensors& st) {
    ASSERT_EQ(st.size(), 2u);
    EXPECT_EQ(st.names(), (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(st.metadata().at("format"), "pt");

    const bm::Tensor& a = st.get("a");
    EXPECT_EQ(a.shape(), (bm::Shape{2, 3}));
    EXPECT_EQ(values(a), (std::vector<float>{0, 1, 2, 3, 4, 5}));

    const bm::Tensor& b = st.get("b");
    EXPECT_EQ(b.shape(), (bm::Shape{4}));
    EXPECT_EQ(values(b), (std::vector<float>{10.5f, -1, 1e-30f, 3.25f}));
}

// ---------------------------------------------------------------------------------------------
// Valid files
// ---------------------------------------------------------------------------------------------

TEST_F(SafeTensorsFile, LoadsTensorsAndMetadata) {
    expect_two_tensors(bm::SafeTensors::load(write(kTwoTensors, kTwoTensorsData)));
}

// Like the real GPT-2 file: the data section starts at a byte offset that is not a multiple of 4.
// Values must still be right, and the Debug CI job (UBSan alignment check) must stay quiet.
TEST_F(SafeTensorsFile, UnalignedDataSection) {
    const std::size_t pad = (4 - (8 + kTwoTensors.size()) % 4 + 3) % 4;  // makes data start ≡ 3 (mod 4)
    ASSERT_EQ((8 + kTwoTensors.size() + pad) % 4, 3u);
    const auto st = bm::SafeTensors::load(write(kTwoTensors, kTwoTensorsData, pad));
    expect_two_tensors(st);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(st.get("a").data()) % alignof(float), 0u);
}

// Header order and data order differ (as in the real file): offsets, not order, decide.
TEST_F(SafeTensorsFile, HeaderOrderIndependentOfDataOrder) {
    const auto st = bm::SafeTensors::load(write(
        R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},)"
        R"("y":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
        {1, 2, 3, 4}));
    EXPECT_EQ(values(st.get("y")), (std::vector<float>{1, 2}));
    EXPECT_EQ(values(st.get("x")), (std::vector<float>{3, 4}));
}

TEST_F(SafeTensorsFile, ScalarAndEmptyTensors) {
    const auto st = bm::SafeTensors::load(write(
        R"({"scalar":{"dtype":"F32","shape":[],"data_offsets":[0,4]},)"
        R"("empty":{"dtype":"F32","shape":[0,5],"data_offsets":[4,4]},)"
        R"("after":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",
        {7.5f, -2}));
    EXPECT_EQ(st.get("scalar").shape(), bm::Shape{});
    EXPECT_EQ(values(st.get("scalar")), (std::vector<float>{7.5f}));
    EXPECT_EQ(st.get("empty").shape(), (bm::Shape{0, 5}));
    EXPECT_EQ(st.get("empty").numel(), 0u);
    EXPECT_EQ(values(st.get("after")), (std::vector<float>{-2}));
}

TEST_F(SafeTensorsFile, ContainsAndMissingName) {
    const auto st = bm::SafeTensors::load(write(kTwoTensors, kTwoTensorsData));
    EXPECT_TRUE(st.contains("a"));
    EXPECT_FALSE(st.contains("missing"));
    try {
        st.get("missing");
        FAIL() << "expected LoadError";
    } catch (const bm::LoadError& e) {
        EXPECT_NE(std::string(e.what()).find("no tensor named 'missing'"), std::string::npos) << e.what();
    }
}

// ---------------------------------------------------------------------------------------------
// Framing and JSON errors
// ---------------------------------------------------------------------------------------------

TEST_F(SafeTensorsFile, MissingFile) { expect_load_error(dir_ / "nope.safetensors", "cannot open"); }

TEST_F(SafeTensorsFile, FileShorterThanLengthField) { expect_load_error(write_raw("abc"), "too short"); }

TEST_F(SafeTensorsFile, HeaderLongerThanFile) {
    std::string bytes(8, '\0');
    bytes[0] = 100;  // claims a 100-byte header, file has 2 more bytes
    expect_load_error(write_raw(bytes + "{}"), "exceeds the file size");
}

TEST_F(SafeTensorsFile, InvalidJson) { expect_load_error(write("{\"a\":"), "invalid JSON header"); }

TEST_F(SafeTensorsFile, HeaderNotAnObject) { expect_load_error(write("[1,2]"), "must be an object"); }

TEST_F(SafeTensorsFile, MetadataValueNotString) {
    expect_load_error(write(R"({"__metadata__":{"format":1}})"), "__metadata__[\"format\"] must be a string");
}

// ---------------------------------------------------------------------------------------------
// Per-tensor errors
// ---------------------------------------------------------------------------------------------

TEST_F(SafeTensorsFile, UnknownDtype) {
    expect_load_error(write(R"({"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}})", {0}),
                      "tensor 'w': unsupported dtype \"F16\"");
}

TEST_F(SafeTensorsFile, OffsetPastDataSection) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", {1, 2}),
                      "tensor 'w': data_offsets end 16 is past the data section (8 bytes)");
}

TEST_F(SafeTensorsFile, BeginAfterEnd) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})", {1, 2}),
                      "tensor 'w': data_offsets begin 8 > end 4");
}

TEST_F(SafeTensorsFile, SizeDoesNotMatchShape) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", {1, 2}),
                      "tensor 'w': data_offsets span 8 bytes, but shape [3] of F32 needs 12");
}

TEST_F(SafeTensorsFile, NegativeShape) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", {1}),
                      "tensor 'w': shape must contain non-negative integers, got -1");
}

TEST_F(SafeTensorsFile, FractionalOffset) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4.0]}})", {1}),
                      "tensor 'w': data_offsets must contain non-negative integers, got 4.0");
}

TEST_F(SafeTensorsFile, RankAboveFour) {
    expect_load_error(write(R"({"w":{"dtype":"F32","shape":[1,1,1,1,1],"data_offsets":[0,4]}})", {1}),
                      "tensor 'w': shape [1,1,1,1,1] has rank 5 (max supported 4)");
}

TEST_F(SafeTensorsFile, ShapeOverflow) {
    expect_load_error(
        write(R"({"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]}})", {1}),
        "overflows");
}

// ---------------------------------------------------------------------------------------------
// Data section must be covered exactly (safetensors spec): no overlaps, holes or trailing bytes
// ---------------------------------------------------------------------------------------------

TEST_F(SafeTensorsFile, OverlappingTensors) {
    expect_load_error(write(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                            R"("b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})",
                            {1, 2, 3}),
                      "tensor 'b': data_offsets begin 4 overlaps the data after tensor 'a' (ends at 8)");
}

TEST_F(SafeTensorsFile, HoleBetweenTensors) {
    expect_load_error(write(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                            R"("b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})",
                            {1, 2, 3}),
                      "tensor 'b': data_offsets begin 8 leaves a gap after tensor 'a' (ends at 4)");
}

TEST_F(SafeTensorsFile, FirstTensorNotAtZero) {
    expect_load_error(write(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})", {1, 2}),
                      "tensor 'a': data_offsets begin 4 leaves a gap at the start of the data section");
}

TEST_F(SafeTensorsFile, TrailingBytesAfterLastTensor) {
    expect_load_error(write(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", {1}, 0, "xyz"),
                      "data section has 3 unused trailing bytes after offset 4 (end of tensor 'a')");
}

TEST_F(SafeTensorsFile, NoTensorsButData) {
    expect_load_error(write(R"({"__metadata__":{}})", {1}), "4 unused trailing bytes");
}

// ---------------------------------------------------------------------------------------------
// The real GPT-2 checkpoint, against a summary written by Python's safetensors library
// (independent of our parser). Skipped when tools/export_reference.py has not been run.
// ---------------------------------------------------------------------------------------------

const fs::path kSourceDir = BAREMETAL_SOURCE_DIR;
const fs::path kModel = kSourceDir / "models/gpt2/model.safetensors";
const fs::path kSummary = kSourceDir / "reference/weights_summary.json";

class Gpt2Checkpoint : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!fs::exists(kModel) || !fs::exists(kSummary)) return;
        const auto t0 = std::chrono::steady_clock::now();
        st_ = new bm::SafeTensors(bm::SafeTensors::load(kModel));
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[   info   ] loaded " << st_->size() << " tensors from " << kModel << " in " << ms << " ms\n";
        summary_ = nlohmann::json::parse(std::ifstream(kSummary))["tensors"];
    }
    static void TearDownTestSuite() {
        delete st_;
        st_ = nullptr;
    }
    void SetUp() override {
        if (st_ == nullptr) GTEST_SKIP() << "run tools/export_reference.py to create " << kModel << " and " << kSummary;
    }

    static inline bm::SafeTensors* st_ = nullptr;  // loaded once (550 MB) for the whole suite
    static inline nlohmann::json summary_;
};

TEST_F(Gpt2Checkpoint, EveryTensorMatchesPythonSummary) {
    std::set<std::string> expected_names;
    for (const auto& [name, _] : summary_.items()) expected_names.insert(name);
    const auto names = st_->names();
    EXPECT_EQ(std::set<std::string>(names.begin(), names.end()), expected_names);

    for (const auto& [name, info] : summary_.items()) {
        SCOPED_TRACE(name);
        ASSERT_TRUE(st_->contains(name));
        const bm::Tensor& t = st_->get(name);
        EXPECT_EQ(info["dtype"], "F32");
        EXPECT_EQ(t.shape(), bm::Shape::from(info["shape"].get<std::vector<std::size_t>>()));

        // First values: exact (bytes are copied, not computed). The JSON double is the exact float32 value.
        const auto first = info["first"].get<std::vector<double>>();
        ASSERT_GE(t.numel(), first.size());
        for (std::size_t i = 0; i < first.size(); ++i) EXPECT_EQ(t.data()[i], static_cast<float>(first[i])) << "i=" << i;

        // Sums in float64: only the summation order differs from numpy.
        double sum = 0, abs_sum = 0;
        for (const float x : std::span<const float>(t.data(), t.numel())) {  // no copy
            sum += x;
            abs_sum += x < 0 ? -double{x} : double{x};
        }
        EXPECT_NEAR(sum, info["sum"].get<double>(), 1e-9 * info["abs_sum"].get<double>() + 1e-12);
        EXPECT_NEAR(abs_sum, info["abs_sum"].get<double>(), 1e-9 * abs_sum + 1e-12);
    }
}

// Structure expected from the GPT-2 small architecture (written from the model, not from the file).
TEST_F(Gpt2Checkpoint, ArchitectureShapes) {
    using Shape = bm::Shape;
    const std::vector<std::pair<std::string, Shape>> per_block = {
        {"ln_1.weight", {768}},          {"ln_1.bias", {768}},
        {"attn.c_attn.weight", {768, 2304}}, {"attn.c_attn.bias", {2304}},
        {"attn.c_proj.weight", {768, 768}},  {"attn.c_proj.bias", {768}},
        {"ln_2.weight", {768}},          {"ln_2.bias", {768}},
        {"mlp.c_fc.weight", {768, 3072}},    {"mlp.c_fc.bias", {3072}},
        {"mlp.c_proj.weight", {3072, 768}},  {"mlp.c_proj.bias", {768}},
        {"attn.bias", {1, 1, 1024, 1024}},  // causal mask buffer, not a weight
    };
    std::size_t expected_count = 0;
    for (int layer = 0; layer < 12; ++layer) {
        for (const auto& [suffix, shape] : per_block) {
            const std::string name = "h." + std::to_string(layer) + "." + suffix;
            EXPECT_EQ(st_->get(name).shape(), shape) << name;
            ++expected_count;
        }
    }
    EXPECT_EQ(st_->get("wte.weight").shape(), (Shape{50257, 768}));
    EXPECT_EQ(st_->get("wpe.weight").shape(), (Shape{1024, 768}));
    EXPECT_EQ(st_->get("ln_f.weight").shape(), (Shape{768}));
    EXPECT_EQ(st_->get("ln_f.bias").shape(), (Shape{768}));
    expected_count += 4;
    EXPECT_EQ(st_->size(), expected_count);  // 12 * 13 + 4 = 160
    EXPECT_FALSE(st_->contains("lm_head.weight"));  // tied to wte
}

}  // namespace
