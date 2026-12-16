# FetchContent and policy CMP0135 are set up in the root CMakeLists.txt.
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # Windows/MSVC only; harmless elsewhere
FetchContent_MakeAvailable(googletest)

add_executable(baremetal_tests
  test_sanity.cpp
  test_safetensors.cpp
  test_tensor.cpp
  test_ops.cpp
  test_embedding.cpp
  test_block.cpp
  reference_data.cpp  # shared access to reference/ (tools/export_reference.py)
)
# nlohmann_json here only reads JSON written by Python (reference/*.json, tests/data/ops_reference.json).
target_link_libraries(baremetal_tests PRIVATE baremetal GTest::gtest_main nlohmann_json::nlohmann_json)
# Lets tests find models/ and reference/ (tools/export_reference.py). If absent they are Skipped, or fail
# when BAREMETAL_REQUIRE_REFERENCE=1 (CI).
target_compile_definitions(baremetal_tests PRIVATE BAREMETAL_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Registers each TEST() as its own ctest entry. Note: this runs the binary at
# build time to list tests, so a crash on startup shows up as a build failure.
include(GoogleTest)
# GTEST_SKIP() would otherwise show up in ctest as "Passed"; report it as "Skipped" instead.
gtest_discover_tests(baremetal_tests
  PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED"  # plain word: brackets get mangled by an extra escaping layer
)
