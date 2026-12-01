#include <gtest/gtest.h>

#include <limits>

// The whole engine assumes IEEE-754 float32 (safetensors F32 data is read as raw bytes).
static_assert(sizeof(float) == 4, "float must be 32-bit");
static_assert(std::numeric_limits<float>::is_iec559, "float must be IEEE-754");

TEST(Sanity, BuildWorks) {
    EXPECT_EQ(1 + 1, 2);
}
