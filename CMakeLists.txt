cmake_minimum_required(VERSION 3.9.6)

project(TinyErode CXX)

option(TINYERODE_TEST "Whether or not to build the test program." OFF)
option(TINYERODE_OPENMP "Whether or not to use OpenMP." ON)
option(TINYERODE_EXAMPLE "Whether or not to build the example program." OFF)

set(TINYERODE_SIMD "AUTO" CACHE STRING
  "Kernel instruction set: AUTO (from the compiler flags), PORTABLE, SSE2, AVX2 or AVX512")
set_property(CACHE TINYERODE_SIMD PROPERTY STRINGS AUTO PORTABLE SSE2 AVX2 AVX512)

if(TINYERODE_OPENMP)
  find_package(OpenMP)
endif(TINYERODE_OPENMP)

add_library(tinyerode INTERFACE)

target_include_directories(tinyerode INTERFACE "${PROJECT_SOURCE_DIR}")

if(TINYERODE_OPENMP AND OpenMP_FOUND)
  target_link_libraries(tinyerode INTERFACE OpenMP::OpenMP_CXX)
endif(TINYERODE_OPENMP AND OpenMP_FOUND)

# Flags that enable each instruction set, per compiler.
if(MSVC)
  set(TINYERODE_FLAGS_SSE2 "")
  set(TINYERODE_FLAGS_AVX2 "/arch:AVX2")
  set(TINYERODE_FLAGS_AVX512 "/arch:AVX512")
else()
  set(TINYERODE_FLAGS_SSE2 "-msse2")
  set(TINYERODE_FLAGS_AVX2 "-mavx2")
  set(TINYERODE_FLAGS_AVX512 "-mavx512f")
endif()

if(NOT TINYERODE_SIMD STREQUAL "AUTO")
  if(NOT TINYERODE_SIMD MATCHES "^(PORTABLE|SSE2|AVX2|AVX512)$")
    message(FATAL_ERROR "Unknown TINYERODE_SIMD value '${TINYERODE_SIMD}'")
  endif()
  target_compile_definitions(tinyerode INTERFACE
    "TINYERODE_SIMD=TINYERODE_SIMD_${TINYERODE_SIMD}")
  if(TINYERODE_FLAGS_${TINYERODE_SIMD})
    target_compile_options(tinyerode INTERFACE ${TINYERODE_FLAGS_${TINYERODE_SIMD}})
  endif()
endif()

add_library(TinyErode::TinyErode ALIAS tinyerode)

if(TINYERODE_EXAMPLE)
  add_subdirectory(example)
endif(TINYERODE_EXAMPLE)

if(TINYERODE_TEST)
  enable_testing()
  add_subdirectory(test)
endif(TINYERODE_TEST)
