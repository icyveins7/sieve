# sieve

A C++ library implementing classical anomaly detection methods.

## Methods

- IRLS (iteratively reweighted least squares) robust smoothing, namespace `sv::irls`
  - `Huber`: Whittaker smoother that replaces the quadratic data term with Huber's loss and solves by IRLS.
  - `HuberTukey`: Huber fit, then Tukey biweight IRLS from that start. Residuals beyond the Tukey cutoff get a near-zero weight.
  - `HuberPSpline`: Huber IRLS on a uniform cubic P-spline. `lambda` is in sample units; integer knot spacing `h` is in samples.
  - `HuberTukeyPSpline`: Huber P-spline fit, then Tukey biweight IRLS from that start.

## Build

CMake 3.16 or newer, a C++17 compiler, and Ninja:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Run the example (built by default):

```
./build/huber_irls_example
```

Build and run the tests (Catch2 v3):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIEVE_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The test binary is also `./build/tests/sieve_tests`.

## Options

| Option | Default | Description | Needs |
| --- | --- | --- | --- |
| `SIEVE_BUILD_EXAMPLES` | `ON` | Build example programs | — |
| `SIEVE_BUILD_TESTS` | `OFF` | Build Catch2 tests | Catch2 v3 |
| `SIEVE_BUILD_BENCHMARKS` | `OFF` | Build Catch2 benchmarks | Catch2 v3 |
| `SIEVE_BLAS_IMPL` | `""` | BLAS backend for P-spline assembly (`OPENBLAS`, `MKL`, or empty for raw) | OpenBLAS or Intel MKL |

Enable options with `-D`:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIEVE_BUILD_TESTS=ON
```

To use BLAS `sgemm`/`dgemm` for P-spline matrix assembly (while keeping the built-in banded Cholesky solver):

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIEVE_BLAS_IMPL=OPENBLAS
```

## Usage

```cpp
#include <sv/irls/huber.hpp>
#include <vector>

const std::vector<double> x{1.0, 2.0, 13.0, 4.0};
const sv::irls::Huber<double> huber(10.0, 1.0);
const std::vector<double> b = huber.fit(x);
// P-spline form: HuberPSpline<double>(10.0, 1.0, 1).fit(x);
```

## License

MIT. See [LICENSE](LICENSE).
