cmake_minimum_required(VERSION 3.16)
project(jaiwake LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(JAIWAKE_PI5 "Compile with Raspberry Pi 5 Cortex-A76 + ARMv8.2 SDOT flags" OFF)

set(JAIWAKE_FLAGS -O3 -Wall -Wextra -fno-exceptions -fno-rtti)
if(JAIWAKE_PI5)
    list(APPEND JAIWAKE_FLAGS -mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    if(APPLE)
        list(APPEND JAIWAKE_FLAGS -mcpu=apple-m1)
    else()
        list(APPEND JAIWAKE_FLAGS -mcpu=native)
    endif()
endif()

add_library(jaiwake_static STATIC src/jaiwake.cpp)
target_include_directories(jaiwake_static PUBLIC include PRIVATE src)
target_compile_options(jaiwake_static PRIVATE ${JAIWAKE_FLAGS})

add_library(jaiwake_shared SHARED src/jaiwake.cpp)
set_target_properties(jaiwake_shared PROPERTIES OUTPUT_NAME jaiwake)
target_include_directories(jaiwake_shared PUBLIC include PRIVATE src)
target_compile_options(jaiwake_shared PRIVATE ${JAIWAKE_FLAGS})
target_link_libraries(jaiwake_shared PRIVATE m)

add_executable(test_kernels tests/test_kernels.cpp)
target_include_directories(test_kernels PRIVATE include src)
target_compile_options(test_kernels PRIVATE ${JAIWAKE_FLAGS})

add_executable(bench_engine tests/bench_engine.cpp)
target_include_directories(bench_engine PRIVATE include src)
target_compile_options(bench_engine PRIVATE ${JAIWAKE_FLAGS})
target_link_libraries(bench_engine PRIVATE jaiwake_static m)
