cmake_minimum_required(VERSION 3.16)
project(sieve VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SIEVE_USE_LAPACK "Use LAPACK for the banded SPD solve" OFF)

set(SIEVE_BANDED_SOLVER src/sv/detail/banded_raw.cpp)
if(SIEVE_USE_LAPACK)
  find_package(LAPACK REQUIRED)
  set(SIEVE_BANDED_SOLVER src/sv/detail/banded_lapack.cpp)
endif()

add_library(sieve
  src/sv/detail/robust.cpp
  src/sv/detail/bspline.cpp
  src/sv/detail/pspline_irls.cpp
  src/sv/detail/banded_generic.cpp
  ${SIEVE_BANDED_SOLVER}
  src/sv/irls/huber.cpp
  src/sv/irls/huber_tukey.cpp
  src/sv/irls/huber_pspline.cpp
  src/sv/irls/huber_tukey_pspline.cpp
)
target_include_directories(sieve
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_features(sieve PUBLIC cxx_std_17)
if(SIEVE_USE_LAPACK)
  target_compile_definitions(sieve PRIVATE SIEVE_USE_LAPACK)
  target_link_libraries(sieve PUBLIC ${LAPACK_LIBRARIES})
endif()

option(SIEVE_BUILD_EXAMPLES "Build example programs" ON)
if(SIEVE_BUILD_EXAMPLES)
  add_executable(huber_irls_example examples/huber_irls.cpp)
  target_link_libraries(huber_irls_example PRIVATE sieve)
endif()

option(SIEVE_BUILD_TESTS "Build Catch2 tests" OFF)
if(SIEVE_BUILD_TESTS)
  find_package(Catch2 3 QUIET)
  if(NOT Catch2_FOUND)
    message(FATAL_ERROR
      "SIEVE_BUILD_TESTS=ON requires Catch2 3, which was not found. "
      "Install Catch2 (package catch2 / libcatch2-dev) or set Catch2_DIR "
      "to the directory that contains Catch2Config.cmake.")
  endif()
  enable_testing()
  add_subdirectory(tests)
endif()

option(SIEVE_BUILD_BENCHMARKS "Build Catch2 benchmarks" OFF)
if(SIEVE_BUILD_BENCHMARKS)
  find_package(Catch2 3 QUIET)
  if(NOT Catch2_FOUND)
    message(FATAL_ERROR
      "SIEVE_BUILD_BENCHMARKS=ON requires Catch2 3, which was not found. "
      "Install Catch2 (package catch2 / libcatch2-dev) or set Catch2_DIR "
      "to the directory that contains Catch2Config.cmake.")
  endif()
  add_subdirectory(benchmarks)
endif()
