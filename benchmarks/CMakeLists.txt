add_executable(sieve_benchmarks
  bench_huber.cpp
)
target_link_libraries(sieve_benchmarks PRIVATE sieve Catch2::Catch2WithMain)
