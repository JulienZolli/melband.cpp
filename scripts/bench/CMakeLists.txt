# Builds scripts/bench/upstream_separate.cpp against an upstream BSRoformer.cpp checkout (BSR_SRC) and a ggml checkout
# (GGML_SRC, melband.cpp's submodule in scripts/bench.sh, so that both engines run on the same ggml).
cmake_minimum_required(VERSION 3.17)
project(upstream_separate C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BSR_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)    # upstream turns CUDA on by default
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(BSR_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_DIR "${GGML_SRC}")
add_subdirectory("${BSR_SRC}" bsr EXCLUDE_FROM_ALL)
add_executable(upstream_separate upstream_separate.cpp)
target_link_libraries(upstream_separate PRIVATE bs_roformer)
target_include_directories(upstream_separate PRIVATE "${BSR_SRC}/third_party")
