// safetensors loader: https://huggingface.co/docs/safetensors
//
// File layout:
//   [8 bytes]  N = header length, unsigned 64-bit little-endian
//   [N bytes]  JSON header: {"name": {"dtype": "F32", "shape": [..], "data_offsets": [begin, end]}, ...,
//                            "__metadata__": {"key": "value", ...}}   (metadata optional)
//   [rest]     data section; data_offsets are relative to its start
//
// Every tensor is copied into its own buffer. We do not mmap + cast: the data section starts right after
// the header, at an arbitrary byte offset (14,291 in GPT-2's file), so a float* into it would be misaligned (UB).
#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bm {

// Only what the engine needs. Any other dtype in a file is rejected with a clear error.
enum class DType { F32 };

// A loaded tensor. The engine's real tensor/view type arrives in step 1.4.
struct Tensor {
    DType dtype = DType::F32;
    std::vector<std::size_t> shape;  // empty shape = scalar (1 element)
    std::vector<float> data;         // row-major; owns the memory, correctly aligned for float
};

// Thrown for any malformed file or failed lookup. The message names the file and, where relevant, the tensor.
struct LoadError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class SafeTensors {
public:
    static SafeTensors load(const std::filesystem::path& path);

    const Tensor& get(std::string_view name) const;  // throws LoadError if missing
    bool contains(std::string_view name) const;
    std::vector<std::string> names() const;  // sorted
    std::size_t size() const { return tensors_.size(); }
    const std::map<std::string, std::string>& metadata() const { return metadata_; }

private:
    // std::less<> enables lookup by std::string_view without building a std::string.
    std::map<std::string, Tensor, std::less<>> tensors_;
    std::map<std::string, std::string> metadata_;
};

}  // namespace bm
