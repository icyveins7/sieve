add_executable(sieve_tests
  test_huber.cpp
  test_cutoff.cpp
  test_banded.cpp
  test_bspline.cpp
  test_pspline_irls.cpp
  test_huber_pspline.cpp
  test_huber_tukey_pspline.cpp
)
target_link_libraries(sieve_tests PRIVATE sieve Catch2::Catch2WithMain)
target_include_directories(sieve_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)

include(Catch)
catch_discover_tests(sieve_tests)
