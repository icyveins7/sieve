cmake_minimum_required(VERSION 3.16)
project(sieve VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(SIEVE_BLAS_IMPL "" CACHE STRING
    "Optional BLAS backend for P-spline assembly: OPENBLAS, MKL, or empty for built-in raw")
string(TOUPPER "${SIEVE_BLAS_IMPL}" SIEVE_BLAS_IMPL_UPPER)

set(SIEVE_BSPLINE_ASSEMBLER src/sv/detail/bspline_raw.cpp)
set(SIEVE_BLAS_LIBS "")
set(SIEVE_BLAS_RPATH "")

if(SIEVE_BLAS_IMPL_UPPER STREQUAL "" OR
   SIEVE_BLAS_IMPL_UPPER STREQUAL "OFF" OR
   SIEVE_BLAS_IMPL_UPPER STREQUAL "NONE")
  # Built-in raw assembly; no external BLAS library linked.
elseif(SIEVE_BLAS_IMPL_UPPER STREQUAL "OPENBLAS")
  find_library(SIEVE_OPENBLAS_LIB NAMES openblas REQUIRED)
  find_package(Threads REQUIRED)
  set(SIEVE_BSPLINE_ASSEMBLER src/sv/detail/bspline_blas.cpp)
  set(SIEVE_BLAS_LIBS ${SIEVE_OPENBLAS_LIB} Threads::Threads m)
elseif(SIEVE_BLAS_IMPL_UPPER STREQUAL "MKL")
  set(_mkl_hints "")
  if(DEFINED ENV{MKLROOT})
    list(APPEND _mkl_hints "$ENV{MKLROOT}/lib/intel64" "$ENV{MKLROOT}/lib")
  endif()
  list(APPEND _mkl_hints "/opt/intel/oneapi/mkl/latest/lib/intel64")

  find_library(SIEVE_MKL_LP64 NAMES mkl_intel_lp64 HINTS ${_mkl_hints} REQUIRED)
  find_library(SIEVE_MKL_SEQ NAMES mkl_sequential HINTS ${_mkl_hints} REQUIRED)
  find_library(SIEVE_MKL_CORE NAMES mkl_core HINTS ${_mkl_hints} REQUIRED)
  find_package(Threads REQUIRED)
  get_filename_component(SIEVE_BLAS_RPATH "${SIEVE_MKL_CORE}" DIRECTORY)
  set(SIEVE_BSPLINE_ASSEMBLER src/sv/detail/bspline_blas.cpp)
  set(SIEVE_BLAS_LIBS
      -Wl,--no-as-needed ${SIEVE_MKL_LP64} ${SIEVE_MKL_SEQ} ${SIEVE_MKL_CORE}
      -Wl,--as-needed Threads::Threads ${CMAKE_DL_LIBS} m)
else()
  message(FATAL_ERROR
    "Unsupported SIEVE_BLAS_IMPL='${SIEVE_BLAS_IMPL}'. "
    "Expected empty/NONE, OPENBLAS, or MKL.")
endif()

add_library(sieve
  src/sv/detail/robust.cpp
  src/sv/detail/bspline.cpp
  ${SIEVE_BSPLINE_ASSEMBLER}
  src/sv/detail/pspline_irls.cpp
  src/sv/detail/banded_generic.cpp
  src/sv/detail/banded_raw.cpp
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
if(SIEVE_BLAS_LIBS)
  target_link_libraries(sieve PUBLIC ${SIEVE_BLAS_LIBS})
endif()
if(SIEVE_BLAS_RPATH)
  target_link_options(sieve INTERFACE "-Wl,-rpath,${SIEVE_BLAS_RPATH}")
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
