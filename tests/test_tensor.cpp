#include "tensor.hpp"

#include <gtest/gtest.h>

#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using bm::ConstView;
using bm::Shape;
using bm::Tensor;
using bm::View;

namespace {

// ---------------------------------------------------------------------------------------------
// Compile-time guarantees
// ---------------------------------------------------------------------------------------------

// Tensor is move-only: no silent copies of large weights. Moves never throw.
static_assert(!std::is_copy_constructible_v<Tensor>);
static_assert(!std::is_copy_assignable_v<Tensor>);
static_assert(std::is_nothrow_move_constructible_v<Tensor>);
static_assert(std::is_nothrow_move_assignable_v<Tensor>);

// "Can this expression be written on a T?" (T = Tensor means an rvalue, T = Tensor& an lvalue).
// A requires-expression outside a template is a hard error when invalid, so these are concepts.
template <class T>
concept CanView = requires(T&& t) { std::forward<T>(t).view(); };
template <class T>
concept CanData = requires(T&& t) { std::forward<T>(t).data(); };
template <class T>
concept CanSlice = requires(T&& t) { std::forward<T>(t)[0]; };
template <class T>
concept CanIndex = requires(T&& t) { std::forward<T>(t)(0); };

// Views, pointers and references into a temporary Tensor would dangle immediately: they do not compile.
static_assert(CanView<Tensor&> && CanView<const Tensor&>);
static_assert(!CanView<Tensor> && !CanView<const Tensor>);
static_assert(CanData<Tensor&> && !CanData<Tensor> && !CanData<const Tensor>);
static_assert(CanSlice<Tensor&> && !CanSlice<Tensor> && !CanSlice<const Tensor>);
static_assert(CanIndex<Tensor&> && !CanIndex<Tensor> && !CanIndex<const Tensor>);

// Implicit conversions to views: from lvalues only, and a const Tensor gives only a ConstView.
static_assert(std::is_convertible_v<Tensor&, View>);
static_assert(std::is_convertible_v<Tensor&, ConstView>);
static_assert(std::is_convertible_v<const Tensor&, ConstView>);
static_assert(!std::is_convertible_v<const Tensor&, View>);
static_assert(!std::is_convertible_v<Tensor, View>);
static_assert(!std::is_convertible_v<Tensor, ConstView>);
static_assert(!std::is_convertible_v<const Tensor, ConstView>);

// View -> ConstView is implicit; the reverse does not exist. Writing through a ConstView does not compile.
static_assert(std::is_convertible_v<View, ConstView>);
static_assert(!std::is_constructible_v<View, ConstView>);
static_assert(std::is_assignable_v<decltype(std::declval<View>()(0)), float>);
static_assert(!std::is_assignable_v<decltype(std::declval<ConstView>()(0)), float>);
static_assert(!std::is_assignable_v<decltype(std::declval<const Tensor&>()(0)), float>);

// A tensor filled with 0, 1, 2, ... so that every value tells where it is stored.
Tensor iota(Shape shape) {
    std::vector<float> data(shape.numel());
    std::iota(data.begin(), data.end(), 0.0f);
    return Tensor(shape, std::move(data));
}

// ---------------------------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------------------------

TEST(Shape, RankAndNumel) {
    const Shape s{2, 3, 4};
    EXPECT_EQ(s.rank(), 3u);
    EXPECT_EQ(s[0], 2u);
    EXPECT_EQ(s[2], 4u);
    EXPECT_EQ(s.numel(), 24u);
}

TEST(Shape, ScalarAndZeroSized) {
    EXPECT_EQ(Shape{}.rank(), 0u);
    EXPECT_EQ(Shape{}.numel(), 1u);  // a scalar holds one element
    EXPECT_EQ((Shape{3, 0, 5}).numel(), 0u);
}

TEST(Shape, DropFirst) {
    EXPECT_EQ((Shape{2, 3, 4}).drop_first(), (Shape{3, 4}));
    EXPECT_EQ((Shape{7}).drop_first(), Shape{});
}

TEST(Shape, Equality) {
    EXPECT_EQ((Shape{2, 3}), (Shape{2, 3}));
    EXPECT_NE((Shape{2, 3}), (Shape{3, 2}));
    EXPECT_NE((Shape{2, 3}), (Shape{2, 3, 1}));  // same numel, different rank
    EXPECT_NE(Shape{}, Shape{1});
}

TEST(Shape, RankAboveMaxThrows) {
    EXPECT_NO_THROW((Shape{1, 1, 1024, 1024}));
    try {
        Shape{1, 2, 3, 4, 5};
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "shape of rank 5 is not supported (max 4): [1, 2, 3, 4, 5]");
    }
}

TEST(Shape, Printing) {
    EXPECT_EQ(bm::to_string(Shape{2, 3}), "[2, 3]");
    EXPECT_EQ(bm::to_string(Shape{}), "[]");
}

// ---------------------------------------------------------------------------------------------
// Tensor: construction, clone, move
// ---------------------------------------------------------------------------------------------

TEST(Tensor, ZeroFilled) {
    const Tensor t(Shape{2, 3});
    EXPECT_EQ(t.shape(), (Shape{2, 3}));
    EXPECT_EQ(t.numel(), 6u);
    for (std::size_t i = 0; i < t.numel(); ++i) EXPECT_EQ(t.data()[i], 0.0f);
}

TEST(Tensor, DefaultIsEmpty) {
    const Tensor t;
    EXPECT_EQ(t.shape(), Shape{0});
    EXPECT_EQ(t.numel(), 0u);
}

TEST(Tensor, WrongDataSizeThrows) {
    try {
        Tensor(Shape{2, 3}, std::vector<float>(5));
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "tensor of shape [2, 3] needs 6 elements, got 5");
    }
}

TEST(Tensor, CloneIsADeepCopy) {
    Tensor a = iota(Shape{2, 2});
    Tensor b = a.clone();
    EXPECT_EQ(b.shape(), a.shape());
    EXPECT_NE(b.data(), a.data());  // a different buffer
    EXPECT_EQ(b(1, 1), 3.0f);
    b(1, 1) = 42.0f;
    EXPECT_EQ(a(1, 1), 3.0f);  // the original is unchanged
}

TEST(Tensor, MoveTransfersBufferAndEmptiesSource) {
    Tensor a = iota(Shape{2, 3});
    const float* buffer = a.data();

    Tensor b(std::move(a));
    EXPECT_EQ(b.data(), buffer);  // same buffer: nothing was copied
    EXPECT_EQ(b.shape(), (Shape{2, 3}));
    EXPECT_EQ(a.shape(), Shape{0});  // NOLINT(bugprone-use-after-move): checking the moved-from state
    EXPECT_EQ(a.numel(), 0u);

    Tensor c;
    c = std::move(b);
    EXPECT_EQ(c.data(), buffer);
    EXPECT_EQ(b.numel(), 0u);  // NOLINT(bugprone-use-after-move)
}

// ---------------------------------------------------------------------------------------------
// Indexing (row-major)
// ---------------------------------------------------------------------------------------------

TEST(Tensor, RowMajorIndexing1D) {
    const Tensor t = iota(Shape{5});
    for (std::size_t i = 0; i < 5; ++i) EXPECT_EQ(t(i), static_cast<float>(i));
}

TEST(Tensor, RowMajorIndexing2D) {
    const std::size_t rows = 3, cols = 4;
    const Tensor t = iota(Shape{rows, cols});
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) EXPECT_EQ(t(i, j), static_cast<float>(i * cols + j)) << i << "," << j;
}

TEST(Tensor, RowMajorIndexing3D) {
    const std::size_t a = 2, b = 3, c = 4;
    const Tensor t = iota(Shape{a, b, c});
    for (std::size_t i = 0; i < a; ++i)
        for (std::size_t j = 0; j < b; ++j)
            for (std::size_t k = 0; k < c; ++k)
                EXPECT_EQ(t(i, j, k), static_cast<float>((i * b + j) * c + k)) << i << "," << j << "," << k;
}

TEST(Tensor, WriteThroughIndex) {
    Tensor t(Shape{2, 2});
    t(1, 0) = 7.0f;
    EXPECT_EQ(t.data()[2], 7.0f);
}

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

TEST(View, SliceFirstDimension) {
    Tensor t = iota(Shape{2, 3, 4});
    const View s = t[1];
    EXPECT_EQ(s.shape(), (Shape{3, 4}));
    EXPECT_EQ(s.data(), t.data() + 12);  // starts at 1 * 3 * 4
    EXPECT_EQ(s(2, 3), t(1, 2, 3));

    const View row = t[1][2];  // a slice of a slice
    EXPECT_EQ(row.shape(), (Shape{4}));
    EXPECT_EQ(row(0), 20.0f);  // (1 * 3 + 2) * 4

    const View scalar = row[3];  // slicing a 1-D view gives a scalar view
    EXPECT_EQ(scalar.shape(), Shape{});
    EXPECT_EQ(scalar(), 23.0f);
}

TEST(View, WritesAreVisibleInOwner) {
    Tensor t(Shape{2, 3});
    View row = t[1];
    row(2) = 5.0f;
    t.view()(0, 0) = 1.0f;
    EXPECT_EQ(t(1, 2), 5.0f);
    EXPECT_EQ(t(0, 0), 1.0f);
}

TEST(View, ConstViewReadsSameData) {
    Tensor t = iota(Shape{2, 3});
    const ConstView cv = t;  // implicit Tensor& -> ConstView
    const View v = t;
    const ConstView from_view = v;  // implicit View -> ConstView
    EXPECT_EQ(cv.data(), t.data());
    EXPECT_EQ(from_view(1, 2), 5.0f);
}

TEST(View, ReshapeSharesData) {
    Tensor t = iota(Shape{2, 6});
    const View r = t.view().reshape(Shape{3, 4});
    EXPECT_EQ(r.data(), t.data());
    EXPECT_EQ(r(2, 3), 11.0f);
    r(0, 1) = -1.0f;
    EXPECT_EQ(t(0, 1), -1.0f);
}

TEST(View, ReshapeWrongNumelThrows) {
    Tensor t(Shape{2, 3});
    try {
        t.view().reshape(Shape{4, 2});
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "cannot reshape [2, 3] (6 elements) to [4, 2] (8 elements)");
    }
}

// ---------------------------------------------------------------------------------------------
// Index checks are asserts: active in Debug (and the Debug + sanitizers CI job), compiled out in Release.
// ---------------------------------------------------------------------------------------------

#ifdef NDEBUG
TEST(TensorDeathTest, IndexOutOfRange) { GTEST_SKIP() << "asserts are compiled out (NDEBUG)"; }
TEST(TensorDeathTest, WrongNumberOfIndices) { GTEST_SKIP() << "asserts are compiled out (NDEBUG)"; }
TEST(TensorDeathTest, SliceOutOfRange) { GTEST_SKIP() << "asserts are compiled out (NDEBUG)"; }
#else
TEST(TensorDeathTest, IndexOutOfRange) {
    const Tensor t(Shape{2, 3});
    EXPECT_DEATH(t(0, 3), "index out of range");
}
TEST(TensorDeathTest, WrongNumberOfIndices) {
    const Tensor t(Shape{2, 3});
    EXPECT_DEATH(t(1), "rank mismatch");
}
TEST(TensorDeathTest, SliceOutOfRange) {
    const Tensor t(Shape{2, 3});
    EXPECT_DEATH(t[2], "slice index out of range");
}
#endif

}  // namespace
