cmake_minimum_required(VERSION 3.16)
project(sieve VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Internal helpers (pentadiagonal Cholesky, MAD, IRLS weights) live in the
# library from the first commit; Huber / HuberTukey sources are added later.
add_library(sieve
  src/sv/detail/robust.cpp
  src/sv/irls/huber.cpp
  src/sv/irls/huber_tukey.cpp
)
target_include_directories(sieve
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_features(sieve PUBLIC cxx_std_17)

option(SIEVE_BUILD_EXAMPLES "Build example programs" ON)
if(SIEVE_BUILD_EXAMPLES)
  add_executable(huber_irls_example examples/huber_irls.cpp)
  target_link_libraries(huber_irls_example PRIVATE sieve)
endif()
