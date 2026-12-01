include(FetchContent)

# CMake >= 3.24 warns about URL downloads unless this policy is set
# (extracted files get the extraction time as their timestamp). The policy
# does not exist in older CMake, so guard it.
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Pinned release tarball: reproducible and faster than a git clone.
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # Windows/MSVC only; harmless elsewhere
FetchContent_MakeAvailable(googletest)

add_executable(baremetal_tests
  test_sanity.cpp
)
target_link_libraries(baremetal_tests PRIVATE GTest::gtest_main baremetal_options)

# Registers each TEST() as its own ctest entry. Note: this runs the binary at
# build time to list tests, so a crash on startup shows up as a build failure.
include(GoogleTest)
gtest_discover_tests(baremetal_tests)
