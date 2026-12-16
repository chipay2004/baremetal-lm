#include "reference_data.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace bm::ref {

namespace fs = std::filesystem;
using json = nlohmann::json;

fs::path source_dir() { return BAREMETAL_SOURCE_DIR; }
fs::path model_path() { return source_dir() / "models/gpt2/model.safetensors"; }

namespace {
fs::path reference_dir() { return source_dir() / "reference"; }

json read_json(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return json::parse(in);
}
}  // namespace

bool reference_available() {
    return fs::exists(model_path()) && fs::exists(reference_dir() / "index.json") &&
           fs::exists(reference_dir() / "weights_summary.json");
}

bool reference_required() {
    const char* v = std::getenv("BAREMETAL_REQUIRE_REFERENCE");
    return v != nullptr && std::string(v) == "1";
}

std::string missing_reference_message() {
    return "reference data missing (" + model_path().string() + ", " + reference_dir().string() +
           "/): run tools/export_reference.py" +
           (reference_required() ? " [BAREMETAL_REQUIRE_REFERENCE=1: missing data is a failure]" : "");
}

const json& index() {
    static const json j = read_json(reference_dir() / "index.json");
    return j;
}

const json& weights_summary() {
    static const json j = read_json(reference_dir() / "weights_summary.json")["tensors"];
    return j;
}

std::vector<std::string> prompts() {
    std::vector<std::string> out;
    for (const auto& [name, _] : index()["prompts"].items()) out.push_back(name);
    return out;
}

std::vector<std::int32_t> token_ids(const std::string& prompt) {
    return index()["prompts"].at(prompt)["token_ids"].get<std::vector<std::int32_t>>();
}

namespace {

// Reads reference/<prompt>/<name>.bin after checking its dtype in index.json and its size against the shape.
template <typename T>
std::vector<T> read_raw(const std::string& prompt, const std::string& name, const char* dtype, Shape& shape) {
    const json& info = index()["prompts"].at(prompt)["tensors"].at(name);
    if (info["dtype"] != dtype) {
        throw std::runtime_error("reference tensor " + prompt + "/" + name + " is " +
                                 info["dtype"].get<std::string>() + ", expected " + dtype);
    }
    shape = Shape::from(info["shape"].get<std::vector<std::size_t>>());
    const fs::path path = reference_dir() / info["file"].get<std::string>();

    const std::uintmax_t expected_bytes = shape.numel() * sizeof(T);
    if (fs::file_size(path) != expected_bytes) {
        throw std::runtime_error(path.string() + " has " + std::to_string(fs::file_size(path)) + " bytes, shape " +
                                 to_string(shape) + " needs " + std::to_string(expected_bytes));
    }
    std::vector<T> data(shape.numel());
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(expected_bytes))) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return data;
}

}  // namespace

Tensor load(const std::string& prompt, const std::string& name) {
    Shape shape;
    std::vector<float> data = read_raw<float>(prompt, name, "F32", shape);
    return Tensor(shape, std::move(data));
}

Float64Reference load_f64(const std::string& prompt, const std::string& name) {
    Float64Reference out;
    out.data = read_raw<double>(prompt, name, "F64", out.shape);
    return out;
}

const SafeTensors& gpt2() {
    static const SafeTensors st = [] {
        const auto t0 = std::chrono::steady_clock::now();
        SafeTensors loaded = SafeTensors::load(model_path());
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[   info   ] loaded " << loaded.size() << " tensors from " << model_path() << " in " << ms
                  << " ms\n";
        return loaded;
    }();
    return st;
}

double max_abs_diff(ConstView a, ConstView b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("max_abs_diff: shapes differ: " + to_string(a.shape()) + " vs " +
                                    to_string(b.shape()));
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < a.numel(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(a.data()[i]) - static_cast<double>(b.data()[i])));
    }
    return worst;
}

double max_abs_diff(ConstView a, const Float64Reference& b) {
    if (a.shape() != b.shape) {
        throw std::invalid_argument("max_abs_diff: shapes differ: " + to_string(a.shape()) + " vs " +
                                    to_string(b.shape));
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < a.numel(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(a.data()[i]) - b.data[i]));
    }
    return worst;
}

double tolerance(ConstView reference) {
    double max_abs = 0.0;
    for (std::size_t i = 0; i < reference.numel(); ++i) {
        max_abs = std::max(max_abs, std::abs(static_cast<double>(reference.data()[i])));
    }
    return kTolerance * std::max(1.0, max_abs);
}

}  // namespace bm::ref
