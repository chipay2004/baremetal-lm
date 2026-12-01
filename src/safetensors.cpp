#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <utility>

#include <nlohmann/json.hpp>

namespace bm {

// Tensor bytes are copied straight into float storage, so the host must use the file's byte order.
static_assert(std::endian::native == std::endian::little, "safetensors data is little-endian");
static_assert(sizeof(float) == 4);

namespace {

using json = nlohmann::json;

// A malicious or corrupt length must not make us allocate gigabytes for the header.
constexpr std::uint64_t kMaxHeaderBytes = 100ull * 1024 * 1024;

// Header entry, validated but not yet read from disk.
struct Entry {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t elements = 0;
    std::uint64_t begin = 0;  // byte offsets, relative to the start of the data section
    std::uint64_t end = 0;
};

class Context {
public:
    explicit Context(const std::filesystem::path& path) : path_(path.string()) {}

    [[noreturn]] void fail(const std::string& what) const { throw LoadError(path_ + ": " + what); }
    [[noreturn]] void fail(const std::string& tensor, const std::string& what) const {
        fail("tensor '" + tensor + "': " + what);
    }

    // nlohmann/json stores non-negative integers as "unsigned", negative ones as "integer" and
    // anything with a '.' or exponent as "float". Accept only the first: get<uint64_t>() would
    // otherwise silently convert -1 or 2.5.
    std::uint64_t to_u64(const json& v, const std::string& tensor, const char* field) const {
        if (!v.is_number_unsigned()) {
            fail(tensor, std::string(field) + " must contain non-negative integers, got " + v.dump());
        }
        return v.get<std::uint64_t>();
    }

private:
    std::string path_;
};

std::string to_string(std::uint64_t v) { return std::to_string(v); }

Entry parse_entry(const Context& ctx, const std::string& name, const json& info, std::uint64_t data_size) {
    if (!info.is_object()) ctx.fail(name, "header entry must be an object, got " + info.dump());

    // dtype
    const auto dtype_it = info.find("dtype");
    if (dtype_it == info.end() || !dtype_it->is_string()) ctx.fail(name, "missing or non-string \"dtype\"");
    const auto dtype = dtype_it->get<std::string>();
    if (dtype != "F32") ctx.fail(name, "unsupported dtype \"" + dtype + "\" (only F32 is supported)");

    Entry e;
    e.name = name;

    // shape, and element count with overflow checks
    const auto shape_it = info.find("shape");
    if (shape_it == info.end() || !shape_it->is_array()) ctx.fail(name, "missing or non-array \"shape\"");
    std::uint64_t elements = 1;  // empty shape = scalar
    for (const auto& dim_json : *shape_it) {
        const std::uint64_t dim = ctx.to_u64(dim_json, name, "shape");
        if (dim != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dim) {
            ctx.fail(name, "shape " + shape_it->dump() + " overflows the element count");
        }
        elements *= dim;
        e.shape.push_back(static_cast<std::size_t>(dim));
    }
    if (e.shape.size() > Shape::kMaxRank) {
        ctx.fail(name, "shape " + shape_it->dump() + " has rank " + std::to_string(e.shape.size()) +
                           " (max supported " + std::to_string(Shape::kMaxRank) + ")");
    }
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float)) {
        ctx.fail(name, "shape " + shape_it->dump() + " overflows the byte size");
    }
    e.elements = static_cast<std::size_t>(elements);

    // data_offsets
    const auto off_it = info.find("data_offsets");
    if (off_it == info.end() || !off_it->is_array() || off_it->size() != 2) {
        ctx.fail(name, "\"data_offsets\" must be an array [begin, end]");
    }
    e.begin = ctx.to_u64((*off_it)[0], name, "data_offsets");
    e.end = ctx.to_u64((*off_it)[1], name, "data_offsets");
    if (e.begin > e.end) {
        ctx.fail(name, "data_offsets begin " + to_string(e.begin) + " > end " + to_string(e.end));
    }
    if (e.end > data_size) {
        ctx.fail(name, "data_offsets end " + to_string(e.end) + " is past the data section (" +
                           to_string(data_size) + " bytes)");
    }
    const std::uint64_t expected_bytes = elements * sizeof(float);
    if (e.end - e.begin != expected_bytes) {
        ctx.fail(name, "data_offsets span " + to_string(e.end - e.begin) + " bytes, but shape " +
                           shape_it->dump() + " of F32 needs " + to_string(expected_bytes));
    }
    return e;
}

// The spec requires the data section to be covered exactly: sorted by begin, the first tensor starts at 0,
// each one starts where the previous ended, and the last ends at the end of the file. This rejects
// overlaps, holes (including at the start) and trailing bytes with one check.
void check_coverage(const Context& ctx, std::vector<Entry>& entries, std::uint64_t data_size) {
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return std::pair(a.begin, a.end) < std::pair(b.begin, b.end);
    });
    std::uint64_t expected = 0;
    const Entry* prev = nullptr;
    for (const Entry& e : entries) {
        if (e.begin != expected) {
            const std::string where = prev ? "after tensor '" + prev->name + "' (ends at " + to_string(expected) + ")"
                                           : "at the start of the data section (offset 0)";
            const char* kind = e.begin < expected ? "overlaps the data " : "leaves a gap ";
            ctx.fail(e.name, std::string("data_offsets begin ") + to_string(e.begin) + " " + kind + where);
        }
        expected = e.end;
        prev = &e;
    }
    if (expected != data_size) {
        ctx.fail("data section has " + to_string(data_size - expected) + " unused trailing bytes after offset " +
                 to_string(expected) + (prev ? " (end of tensor '" + prev->name + "')" : std::string()));
    }
}

}  // namespace

SafeTensors SafeTensors::load(const std::filesystem::path& path) {
    const Context ctx(path);

    std::ifstream in(path, std::ios::binary);
    if (!in) ctx.fail("cannot open file");
    in.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);

    // 1. Header length: 8 bytes, little-endian, assembled byte by byte.
    if (file_size < 8) ctx.fail("file is " + to_string(file_size) + " bytes, too short for the 8-byte header length");
    std::array<unsigned char, 8> len_bytes{};
    in.read(reinterpret_cast<char*>(len_bytes.data()), len_bytes.size());
    std::uint64_t header_len = 0;
    for (std::size_t i = 0; i < len_bytes.size(); ++i) header_len |= std::uint64_t{len_bytes[i]} << (8 * i);
    if (header_len > file_size - 8) {
        ctx.fail("header length " + to_string(header_len) + " exceeds the file size (" + to_string(file_size) + ")");
    }
    if (header_len > kMaxHeaderBytes) ctx.fail("header length " + to_string(header_len) + " exceeds the 100 MB limit");
    const std::uint64_t data_start = 8 + header_len;
    const std::uint64_t data_size = file_size - data_start;

    // 2. JSON header.
    std::string header_text(static_cast<std::size_t>(header_len), '\0');
    if (!in.read(header_text.data(), static_cast<std::streamsize>(header_len))) ctx.fail("cannot read header");
    json header;
    try {
        header = json::parse(header_text);
    } catch (const json::exception& e) {
        ctx.fail(std::string("invalid JSON header: ") + e.what());
    }
    if (!header.is_object()) ctx.fail("JSON header must be an object");

    // 3. Validate every entry before reading any data.
    SafeTensors result;
    std::vector<Entry> entries;
    for (const auto& [name, info] : header.items()) {
        if (name == "__metadata__") {
            if (!info.is_object()) ctx.fail("__metadata__ must be an object");
            for (const auto& [key, value] : info.items()) {
                if (!value.is_string()) ctx.fail("__metadata__[\"" + key + "\"] must be a string");
                result.metadata_[key] = value.get<std::string>();
            }
            continue;
        }
        entries.push_back(parse_entry(ctx, name, info, data_size));
    }
    check_coverage(ctx, entries, data_size);

    // 4. Copy each tensor into its own (correctly aligned) float buffer.
    for (const Entry& e : entries) {
        std::vector<float> data(e.elements);
        if (e.elements > 0) {
            in.seekg(static_cast<std::streamoff>(data_start + e.begin));
            // Writing raw bytes into float objects through char* is well-defined (unlike casting a byte
            // buffer to float*).
            if (!in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(e.end - e.begin))) {
                ctx.fail(e.name, "cannot read tensor data");
            }
        }
        result.tensors_.emplace(e.name, Tensor(Shape::from(e.shape), std::move(data)));
    }
    return result;
}

const Tensor& SafeTensors::get(std::string_view name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw LoadError("no tensor named '" + std::string(name) + "'");
    return it->second;
}

bool SafeTensors::contains(std::string_view name) const { return tensors_.find(name) != tensors_.end(); }

std::vector<std::string> SafeTensors::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [name, tensor] : tensors_) out.push_back(name);
    return out;
}

}  // namespace bm
