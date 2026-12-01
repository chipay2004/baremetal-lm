// Minimal float32 tensor types. Row-major, contiguous only (no strides):
//
//   Tensor     owns its data (std::vector<float>); move-only, copy explicitly with clone().
//   View       non-owning, mutable:   pointer + shape.
//   ConstView  non-owning, read-only: pointer + shape.
//
// Every view the forward pass needs (a row of a matrix, an embedding row, one attention head in
// [heads, seq, head_dim]) is a slice along the first dimension, which stays contiguous. The one strided case
// (a head inside qkv [seq, 3*768]) is copied into [heads, seq, head_dim], as Hugging Face does.
//
// Lifetime: a view does not keep its Tensor alive. Views of temporaries do not compile (ref-qualifiers below);
// a view that outlives a named Tensor is a bug that ASan catches in Debug builds.
//
// Errors: index checks are asserts (hot path; active in Debug, free in Release). Shape errors in constructors
// and reshape() always throw std::invalid_argument.
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace bm {

// Up to 4 dimensions, stored inline (no heap allocation per view). Rank 0 is a scalar (1 element).
class Shape {
public:
    static constexpr std::size_t kMaxRank = 4;  // highest in GPT-2: attn.bias [1, 1, 1024, 1024]

    Shape() = default;
    Shape(std::initializer_list<std::size_t> dims) : Shape(std::span<const std::size_t>(dims.begin(), dims.size())) {}
    static Shape from(std::span<const std::size_t> dims) { return Shape(dims); }

    std::size_t rank() const { return rank_; }
    std::size_t operator[](std::size_t i) const {
        assert(i < rank_ && "Shape index out of range");
        return dims_[i];
    }
    std::size_t numel() const {
        std::size_t n = 1;
        for (std::size_t i = 0; i < rank_; ++i) n *= dims_[i];
        return n;
    }
    // [a, b, c] -> [b, c]: the shape of one slice along the first dimension.
    Shape drop_first() const {
        assert(rank_ > 0 && "drop_first() on a scalar shape");
        Shape s;
        s.rank_ = rank_ - 1;
        for (std::size_t i = 1; i < rank_; ++i) s.dims_[i - 1] = dims_[i];
        return s;
    }

    // Unused trailing dims are always 0, so member-wise comparison is exact.
    bool operator==(const Shape&) const = default;

private:
    explicit Shape(std::span<const std::size_t> dims);  // throws std::invalid_argument if rank > kMaxRank

    std::array<std::size_t, kMaxRank> dims_{};
    std::size_t rank_ = 0;
};

std::ostream& operator<<(std::ostream& os, const Shape& shape);  // "[2, 3]"; also used by gtest messages
std::string to_string(const Shape& shape);

namespace detail {
[[noreturn]] void throw_reshape_error(const Shape& from, const Shape& to);
}

// T is float (View) or const float (ConstView). This is the only template: it exists for const-correctness.
template <class T>
class BasicView {
public:
    BasicView() = default;
    BasicView(T* data, Shape shape) : data_(data), shape_(shape) {}

    // View -> ConstView is implicit; ConstView -> View does not exist.
    template <class U>
        requires(std::is_const_v<T> && std::is_same_v<U, std::remove_const_t<T>>)
    BasicView(const BasicView<U>& other) : data_(other.data()), shape_(other.shape()) {}

    T* data() const { return data_; }
    const Shape& shape() const { return shape_; }
    std::size_t rank() const { return shape_.rank(); }
    std::size_t numel() const { return shape_.numel(); }

    // Element access, row-major. The number of indices must equal the rank.
    T& operator()() const {
        assert(rank() == 0 && "rank mismatch: 0 indices");
        return data_[0];
    }
    T& operator()(std::size_t i) const {
        assert(rank() == 1 && "rank mismatch: 1 index");
        assert(i < shape_[0] && "index out of range");
        return data_[i];
    }
    T& operator()(std::size_t i, std::size_t j) const {
        assert(rank() == 2 && "rank mismatch: 2 indices");
        assert(i < shape_[0] && j < shape_[1] && "index out of range");
        return data_[i * shape_[1] + j];
    }
    T& operator()(std::size_t i, std::size_t j, std::size_t k) const {
        assert(rank() == 3 && "rank mismatch: 3 indices");
        assert(i < shape_[0] && j < shape_[1] && k < shape_[2] && "index out of range");
        return data_[(i * shape_[1] + j) * shape_[2] + k];
    }

    // Slice i along the first dimension: [a, b, c][i] is the contiguous [b, c] block starting at i * b * c.
    BasicView operator[](std::size_t i) const {
        assert(rank() > 0 && "cannot slice a scalar");
        assert(i < shape_[0] && "slice index out of range");
        const Shape inner = shape_.drop_first();
        return BasicView(data_ + i * inner.numel(), inner);
    }

    // Same data, different shape (free: the data is contiguous). Throws if the element count differs.
    BasicView reshape(Shape shape) const {
        if (shape.numel() != numel()) detail::throw_reshape_error(shape_, shape);
        return BasicView(data_, shape);
    }

private:
    T* data_ = nullptr;
    Shape shape_;
};

using View = BasicView<float>;
using ConstView = BasicView<const float>;

class Tensor {
public:
    Tensor() = default;  // empty: shape [0], no data
    explicit Tensor(Shape shape) : shape_(shape), data_(shape.numel(), 0.0f) {}  // zero-filled
    Tensor(Shape shape, std::vector<float> data);  // throws std::invalid_argument if data.size() != numel

    // No silent copies (`auto w = st.get("wte.weight")` would copy 150 MB). Use clone() when a copy is wanted.
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    // Hand-written moves: the source must become a consistent empty tensor. A defaulted move would empty the
    // vector but keep the old shape, so the moved-from tensor would claim elements it does not have.
    Tensor(Tensor&& other) noexcept : shape_(std::exchange(other.shape_, Shape{0})), data_(std::move(other.data_)) {
        other.data_.clear();
    }
    Tensor& operator=(Tensor&& other) noexcept {
        shape_ = std::exchange(other.shape_, Shape{0});
        data_ = std::move(other.data_);
        other.data_.clear();
        return *this;
    }
    ~Tensor() = default;

    Tensor clone() const { return Tensor(shape_, data_); }

    const Shape& shape() const { return shape_; }
    std::size_t rank() const { return shape_.rank(); }
    std::size_t numel() const { return shape_.numel(); }

    // Everything that hands out a pointer, reference or view into the data works only on lvalues:
    // on a temporary it would dangle immediately, so it does not compile. (const&& is deleted too,
    // otherwise a const temporary would bind to the const& overload.)
    float* data() & { return data_.data(); }
    const float* data() const& { return data_.data(); }
    void data() && = delete;
    void data() const&& = delete;

    View view() & { return View(data_.data(), shape_); }
    ConstView view() const& { return ConstView(data_.data(), shape_); }
    void view() && = delete;
    void view() const&& = delete;

    // Lets ops take (ConstView in, View out) and be called with Tensors directly.
    operator View() & { return view(); }
    operator ConstView() const& { return view(); }
    operator View() && = delete;
    operator ConstView() const&& = delete;

    View operator[](std::size_t i) & { return view()[i]; }
    ConstView operator[](std::size_t i) const& { return view()[i]; }
    void operator[](std::size_t) && = delete;
    void operator[](std::size_t) const&& = delete;

    template <class... I>
    float& operator()(I... idx) & {
        return view()(static_cast<std::size_t>(idx)...);
    }
    template <class... I>
    const float& operator()(I... idx) const& {
        return view()(static_cast<std::size_t>(idx)...);
    }
    template <class... I>
    void operator()(I...) && = delete;
    template <class... I>
    void operator()(I...) const&& = delete;

private:
    Shape shape_{0};
    std::vector<float> data_;
};

}  // namespace bm
