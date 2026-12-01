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

#include "tensor.hpp"

namespace bm {

// Only F32 tensors are supported (the loader rejects any other dtype), so loaded tensors are plain bm::Tensor.

// Thrown for any malformed file or failed lookup. The message names the file and, where relevant, the tensor.
struct LoadError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Move-only (it holds move-only Tensors): the weights are never copied by accident.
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
