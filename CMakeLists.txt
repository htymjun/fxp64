cmake_minimum_required(VERSION 3.24)
# Header-only library.  Only the tests and the tutorial are compiled, and only when this is the top-level project.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(FXP64_TOP ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 90 100 103 120)
  endif()
else()
  set(FXP64_TOP OFF)
endif()
project(fxp64 LANGUAGES CXX CUDA)
option(FXP64_BUILD_TESTS "Build the unit tests and the tutorial" ${FXP64_TOP})

# fxp64::fxp64  the whole library, no dependency
add_library(fxp64 INTERFACE)
add_library(fxp64::fxp64 ALIAS fxp64)
target_include_directories(fxp64 INTERFACE include)
target_compile_features(fxp64 INTERFACE cuda_std_17)

if(FXP64_BUILD_TESTS)
  enable_testing()
  add_executable(test_arith tests/test_arith.cu)
  target_link_libraries(test_arith PRIVATE fxp64::fxp64)
  add_test(NAME arith COMMAND test_arith)
  add_executable(tutorial_basics tutorial/basics.cu)
  target_link_libraries(tutorial_basics PRIVATE fxp64::fxp64)
  add_test(NAME tutorial COMMAND tutorial_basics)
  # Benchmark of acc<F>, not a test: run it by hand
  add_executable(bench_acc bench/bench_acc.cu)
  target_link_libraries(bench_acc PRIVATE fxp64::fxp64)
  target_compile_options(bench_acc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
  # One GPU process at a time, also under ctest -j: starting several at once can fail with "out of memory"
  set_tests_properties(arith tutorial PROPERTIES RESOURCE_LOCK gpu)
endif()
