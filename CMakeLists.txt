cmake_minimum_required(VERSION 3.20)
project(velox CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /O2 /arch:AVX2 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native
                        -ffast-math -fno-finite-math-only)
endif()

include_directories(${CMAKE_SOURCE_DIR}/include)

# --- core static library ---
add_library(velox_core STATIC
    src/memory.cpp
    src/tensor.cpp
    src/ops.cpp
    src/ops_nn.cpp
    src/autograd.cpp
    src/optim.cpp
    src/io.cpp
)

# --- tests ---
add_executable(velox_tests tests/test_main.cpp)
target_link_libraries(velox_tests PRIVATE velox_core)

# --- bench ---
add_executable(bench_matmul bench/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE velox_core)

# --- examples ---
add_executable(train_mlp examples/train_mlp.cpp)
target_link_libraries(train_mlp PRIVATE velox_core)

add_executable(train_lenet examples/train_lenet.cpp)
target_link_libraries(train_lenet PRIVATE velox_core)

add_executable(train_lstm examples/train_lstm.cpp)
target_link_libraries(train_lstm PRIVATE velox_core)

add_executable(train_transformer examples/train_transformer.cpp)
target_link_libraries(train_transformer PRIVATE velox_core)

enable_testing()
add_test(NAME velox_tests COMMAND velox_tests)
