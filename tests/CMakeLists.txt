add_executable(sieve_tests
  test_huber.cpp
  test_cutoff.cpp
)
target_link_libraries(sieve_tests PRIVATE sieve Catch2::Catch2WithMain)

include(Catch)
catch_discover_tests(sieve_tests)
