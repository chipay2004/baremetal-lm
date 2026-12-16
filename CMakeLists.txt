cmake_minimum_required(VERSION 3.20)

project(baremetal_lm LANGUAGES CXX)

# Standard C++20, no GNU extensions, so the code stays portable across compilers.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# build/compile_commands.json: lets editors (VS Code cpptools, clangd) see the real flags, e.g. C++20.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to Release for single-config generators (Makefiles, Ninja).
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BAREMETAL_NATIVE "Compile with -march=native (benchmarks only; off for portable CI binaries)" OFF)
option(BAREMETAL_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(BAREMETAL_BUILD_TESTS "Build the GoogleTest suite" ON)

# Every target in the project links this to get the same warnings and flags,
# without touching global CMAKE_CXX_FLAGS (which would also leak into GoogleTest).
add_library(baremetal_options INTERFACE)
target_compile_options(baremetal_options INTERFACE -Wall -Wextra -Wpedantic)

if(BAREMETAL_NATIVE)
  target_compile_options(baremetal_options INTERFACE -march=native)
endif()

if(BAREMETAL_SANITIZE)
  # The sanitizer runtimes must be linked too, not only used at compile time.
  set(BAREMETAL_SANITIZE_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_compile_options(baremetal_options INTERFACE ${BAREMETAL_SANITIZE_FLAGS})
  target_link_options(baremetal_options INTERFACE ${BAREMETAL_SANITIZE_FLAGS})
endif()

# --- Third-party dependencies (pinned release tarballs: reproducible and faster than git clones) ---
include(FetchContent)

# CMake >= 3.24 warns about URL downloads unless this policy is set
# (extracted files get the extraction time as their timestamp). The policy
# does not exist in older CMake, so guard it.
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# JSON parser for the safetensors header (allowed by the project rules; used only in safetensors.cpp).
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(nlohmann_json)

# --- Engine library ---
add_library(baremetal
  src/safetensors.cpp
  src/tensor.cpp
  src/ops.cpp
  src/gelu.cpp
  src/model.cpp
)
target_include_directories(baremetal PUBLIC src)
# nlohmann/json is PRIVATE: it stays an implementation detail of the .cpp, not part of our public headers.
target_link_libraries(baremetal
  PUBLIC baremetal_options
  PRIVATE nlohmann_json::nlohmann_json
)

if(BAREMETAL_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
