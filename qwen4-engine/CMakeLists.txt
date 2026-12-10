cmake_minimum_required(VERSION 3.24)
project(qwen4-engine CUDA CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 120)  # RTX 5070 Ti (Blackwell)

find_package(CUDAToolkit REQUIRED)

add_library(qwen4 STATIC
    src/gguf.cpp
    src/kernels.cu
    src/model.cpp
    src/tokenizer.cpp
)
target_include_directories(qwen4 PUBLIC src)
target_compile_definitions(qwen4 PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(qwen4 PUBLIC CUDA::cudart)

add_executable(qwen4-test src/test.cpp)
target_link_libraries(qwen4-test PRIVATE qwen4)

add_executable(qwen4-bench src/bench.cpp)
target_link_libraries(qwen4-bench PRIVATE qwen4)

add_executable(qwen4-server src/server.cpp)
target_link_libraries(qwen4-server PRIVATE qwen4 ws2_32)
