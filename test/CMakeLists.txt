cmake_minimum_required(VERSION 3.9.6)

add_library(erode_test_stb stb_impl.cpp)

add_executable(erode_test
  main.cpp
  debug.hpp
  debug.cpp)

target_link_libraries(erode_test PRIVATE TinyErode::TinyErode erode_test_stb)

if(NOT MSVC)
  set(TINYERODE_WARNINGS -Wall -Wextra -Werror -Wfatal-errors)
  target_compile_options(erode_test PRIVATE ${TINYERODE_WARNINGS})
endif(NOT MSVC)

set_target_properties(erode_test
  PROPERTIES
    OUTPUT_NAME run_test
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# Stability scenarios, using whichever kernel the library is configured with.

add_executable(erode_stress stress.cpp)
target_link_libraries(erode_stress PRIVATE TinyErode::TinyErode)
target_compile_options(erode_stress PRIVATE ${TINYERODE_WARNINGS})
set_target_properties(erode_stress
  PROPERTIES
    OUTPUT_NAME run_stress
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
add_test(NAME stress COMMAND erode_stress)

# One verification/benchmark executable per kernel. They are separate programs
# (rather than one program with several kernels) because code compiled for
# AVX-512 could otherwise be picked by the linker for shared inline functions
# and crash on CPUs without it.

# SCALAR is the portable kernel without vector extensions: what compilers
# other than GCC and Clang get.
set(TINYERODE_KERNELS PORTABLE SCALAR)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86|x86)$")
  list(APPEND TINYERODE_KERNELS SSE2 AVX2 AVX512)
endif()

foreach(kernel ${TINYERODE_KERNELS})
  string(TOLOWER ${kernel} name)
  set(target erode_bench_${name})
  add_executable(${target} bench.cpp)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${target} PRIVATE TinyErode::TinyErode)
  if(kernel STREQUAL "SCALAR")
    target_compile_definitions(${target} PRIVATE
      TINYERODE_SIMD=TINYERODE_SIMD_PORTABLE TINYERODE_PORTABLE_WIDTH=1)
  else()
    target_compile_definitions(${target} PRIVATE
      "TINYERODE_SIMD=TINYERODE_SIMD_${kernel}")
  endif()
  if(TINYERODE_FLAGS_${kernel})
    target_compile_options(${target} PRIVATE ${TINYERODE_FLAGS_${kernel}})
  endif()
  if(NOT MSVC)
    # Keep the compiler from fusing multiplies and adds into FMAs, which would
    # make the kernels round differently from each other.
    target_compile_options(${target} PRIVATE ${TINYERODE_WARNINGS} -ffp-contract=off)
  endif()
  set_target_properties(${target}
    PROPERTIES
      OUTPUT_NAME run_bench_${name}
      RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

  set(dump "${CMAKE_CURRENT_BINARY_DIR}/result_${name}.bin")
  add_test(NAME verify_${name} COMMAND ${target} --quick --dump ${dump})
  set_tests_properties(verify_${name} PROPERTIES
    SKIP_RETURN_CODE 77
    FIXTURES_SETUP result_${name})

  # Every kernel must produce exactly the same result as the portable one.
  if(NOT kernel STREQUAL "PORTABLE")
    add_test(NAME identical_${name}
      COMMAND ${CMAKE_COMMAND} -E compare_files
        "${CMAKE_CURRENT_BINARY_DIR}/result_portable.bin" ${dump})
    set_tests_properties(identical_${name} PROPERTIES
      FIXTURES_REQUIRED "result_portable;result_${name}")
  endif()
endforeach()
