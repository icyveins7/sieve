# Benchmark log

This file is append-only. Newest entries go at the bottom. Do not rewrite older entries.

The main number is time per iteration: the Catch2 mean time of one `fit()` call, divided by the number of banded solves in that fit.

- Huber: 1 initial Whittaker solve + 10 IRLS iterations = 11 solves
- HuberTukey: 1 initial Whittaker solve + 10 Huber iterations + 10 Tukey iterations = 21 solves

Each entry shows the time-per-iteration table first, then the mean fit time. Iteration cells are `time per iteration ms ± std. dev. ms`. The standard deviation is the Catch2 fit-time std. dev. divided by the same solve count. Times are in milliseconds.

Fixed settings: `tol = 0`, `max_iter = 10`, `lambda = 5`, `sigma = 0.1`. With `tol = 0` the stopping check never fires, so each stage runs exactly 10 iterations.

Build and run:

```
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DSIEVE_BUILD_BENCHMARKS=ON
cmake --build build
./build/benchmarks/sieve_benchmarks --benchmark-samples 50
```

## 2026-12-29

- Commit: `f9eac697cc2ae11966434424900b085d27a08805`
- Machine: cloud VM, Intel(R) Xeon(R) Processor, 4 logical CPUs
- Compiler: g++ 13.3.0, Release flags `-O3 -DNDEBUG -std=c++17`
- Samples: 50 per case, two runs
- Command: `./build/benchmarks/sieve_benchmarks --benchmark-samples 50 --benchmark-warmup-time 50`

N=1e3 and HuberTukey float N=1e5 were outlier-affected.

### Run 1: time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---|---|---|---|
| 1000 | 0.061 ± 0.162 | 0.048 ± 0.068 | 0.057 ± 0.069 | 0.047 ± 0.003 |
| 10000 | 0.386 ± 0.010 | 0.388 ± 0.012 | 0.476 ± 0.022 | 0.475 ± 0.016 |
| 100000 | 4.085 ± 0.256 | 6.268 ± 3.190 | 5.326 ± 0.564 | 5.756 ± 0.797 |
| 1000000 | 66.730 ± 9.633 | 67.099 ± 10.811 | 95.119 ± 16.269 | 95.367 ± 13.233 |

### Run 1: mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---:|---:|---:|---:|
| 1000 | 0.674 | 1.013 | 0.623 | 0.994 |
| 10000 | 4.241 | 8.147 | 5.231 | 9.985 |
| 100000 | 44.936 | 131.631 | 58.585 | 120.871 |
| 1000000 | 734.025 | 1409.070 | 1046.310 | 2002.710 |

### Run 2: time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---|---|---|---|
| 1000 | 0.038 ± 0.003 | 0.039 ± 0.001 | 0.060 ± 0.060 | 0.057 ± 0.067 |
| 10000 | 0.396 ± 0.068 | 0.386 ± 0.005 | 0.467 ± 0.019 | 0.479 ± 0.030 |
| 100000 | 4.034 ± 0.183 | 4.163 ± 0.283 | 6.302 ± 1.534 | 5.347 ± 0.164 |
| 1000000 | 64.060 ± 8.152 | 64.631 ± 7.169 | 101.784 ± 22.861 | 87.120 ± 6.301 |

### Run 2: mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---:|---:|---:|---:|
| 1000 | 0.418 | 0.815 | 0.663 | 1.200 |
| 10000 | 4.358 | 8.099 | 5.133 | 10.055 |
| 100000 | 44.375 | 87.421 | 69.317 | 112.289 |
| 1000000 | 704.663 | 1357.260 | 1119.620 | 1829.520 |

## 2026-12-29, raw solver and LAPACK

- Commit: `d7658d971713caaa900b2018f279b8ccb4a1956c`
- Machine: cloud VM, Intel(R) Xeon(R) Processor, 4 logical CPUs
- Compiler: g++ 13.3.0, Release flags `-O3 -DNDEBUG -std=c++17`
- LAPACK: OpenBLAS 0.3.26, built `SINGLE_THREADED`. Threading was off; `OPENBLAS_NUM_THREADS` was unset. A separate `OPENBLAS_NUM_THREADS=1` run was skipped because this build cannot start extra threads.
- Builds: raw solver (`SIEVE_USE_LAPACK=OFF`) and `SIEVE_USE_LAPACK=ON`
- Samples: 50 per case, one run of each build
- Command: `./build/benchmarks/sieve_benchmarks --benchmark-samples 50 --benchmark-warmup-time 50`

The LAPACK path is the same computation as `scipy.linalg.solveh_banded(ab, b)` with the default `lower=False`. That call uses `?pbsv` on upper-form band storage. This library calls `spbsv` / `dpbsv` with `UPLO = 'U'`, which matches `lower=False`. `lower=True` would be the `UPLO = 'L'` layout.

Band layout, `kd = 2`, `ldab = 3`, column `j`:

- row 2: diagonal of `W + lambda * D2^T D2`
- row 1: first superdiagonal, `j >= 1`
- row 0: second superdiagonal, `j >= 2`

```python
import numpy as np
from scipy.linalg import solveh_banded

# N=5, lambda=5, W + lambda D2^T D2. Upper form: diagonal on row 2.
w = np.array([1.0, 0.5, 0.8, 1.0, 0.2])
x = np.array([1.0, 2.0, 9.0, 4.0, 5.0])
lam = 5.0
diag = w + lam * np.array([1.0, 5.0, 6.0, 5.0, 1.0])
od1 = lam * np.array([-2.0, -4.0, -4.0, -2.0])
od2 = lam * np.array([1.0, 1.0, 1.0])
ab = np.zeros((3, 5))
ab[2, :] = diag
ab[1, 1:] = od1
ab[0, 2:] = od2
b = solveh_banded(ab, w * x, lower=False)
```

### Raw: time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---|---|---|---|
| 1000 | 0.037 ± 0.001 | 0.038 ± 0.001 | 0.044 ± 0.001 | 0.045 ± 0.0005 |
| 10000 | 0.364 ± 0.002 | 0.374 ± 0.001 | 0.448 ± 0.006 | 0.458 ± 0.002 |
| 100000 | 3.758 ± 0.016 | 3.869 ± 0.015 | 4.765 ± 0.026 | 4.873 ± 0.017 |
| 1000000 | 50.404 ± 0.235 | 50.078 ± 0.225 | 64.334 ± 1.435 | 70.574 ± 1.021 |

### Raw: mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---:|---:|---:|---:|
| 1000 | 0.403 | 0.791 | 0.487 | 0.952 |
| 10000 | 4.002 | 7.860 | 4.932 | 9.614 |
| 100000 | 41.333 | 81.239 | 52.413 | 102.331 |
| 1000000 | 554.441 | 1051.630 | 707.678 | 1482.050 |

### LAPACK: time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---|---|---|---|
| 1000 | 0.118 ± 0.017 | 0.126 ± 0.016 | 0.101 ± 0.002 | 0.100 ± 0.001 |
| 10000 | 1.340 ± 0.049 | 1.572 ± 0.078 | 1.611 ± 0.009 | 1.619 ± 0.006 |
| 100000 | 16.369 ± 0.027 | 16.471 ± 0.021 | 17.651 ± 0.135 | 17.701 ± 0.378 |
| 1000000 | 169.192 ± 19.013 | 151.152 ± 27.132 | 135.704 ± 2.064 | 173.404 ± 27.469 |

### LAPACK: mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double |
|---:|---:|---:|---:|---:|
| 1000 | 1.300 | 2.651 | 1.113 | 2.109 |
| 10000 | 14.743 | 33.011 | 17.722 | 34.000 |
| 100000 | 180.055 | 345.887 | 194.157 | 371.716 |
| 1000000 | 1861.110 | 3174.200 | 1492.740 | 3641.480 |

## 2026-12-29, P-spline smoothers

- Commit: `cb23572e78a9f1a7fe9df4380a106daac7203f24`
- Machine: cloud VM, Intel(R) Xeon(R) Processor, 4 logical CPUs
- Compiler: g++ 13.3.0, Release flags `-O3 -DNDEBUG -std=c++17`
- Build: raw solver (`SIEVE_USE_LAPACK=OFF`)
- Samples: 50 per case, one run
- Command: `./build/benchmarks/sieve_benchmarks --benchmark-samples 50 --benchmark-warmup-time 50`
- P-spline knot spacing: `h = 10`

HuberPSpline and HuberTukeyPSpline use the same solve counts as the Whittaker classes: 11 solves for a Huber fit and 21 solves for a Huber-then-Tukey fit. `lambda = 5` is in sample units; the P-spline coefficient penalty uses `lambda / h^3`. The cubic basis is the integer-`h` phase table, built once per fit, with solve buffers reused across iterations.

Huber float N=1000, HuberPSpline float N=10000, and several N=100000 and N=1000000 cells were outlier-affected.

### Time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double | HuberPSpline float | HuberTukeyPSpline float | HuberPSpline double | HuberTukeyPSpline double |
|---:|---|---|---|---|---|---|---|---|
| 1000 | 0.036 ± 0.013 | 0.034 ± 0.001 | 0.041 ± 0.001 | 0.042 ± 0.001 | 0.019 ± 0.001 | 0.019 ± 0.001 | 0.020 ± 0.001 | 0.021 ± 0.001 |
| 10000 | 0.339 ± 0.004 | 0.341 ± 0.005 | 0.427 ± 0.005 | 0.517 ± 0.156 | 0.253 ± 0.262 | 0.208 ± 0.095 | 0.210 ± 0.028 | 0.214 ± 0.005 |
| 100000 | 3.632 ± 0.072 | 3.608 ± 0.026 | 4.920 ± 0.166 | 5.677 ± 1.168 | 2.097 ± 0.566 | 2.210 ± 0.533 | 2.096 ± 0.203 | 3.042 ± 1.131 |
| 1000000 | 56.129 ± 8.435 | 53.659 ± 6.566 | 96.295 ± 26.958 | 85.179 ± 13.057 | 32.341 ± 11.922 | 22.594 ± 2.387 | 36.629 ± 6.801 | 34.313 ± 4.735 |

### Mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double | HuberPSpline float | HuberTukeyPSpline float | HuberPSpline double | HuberTukeyPSpline double |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.398 | 0.717 | 0.456 | 0.888 | 0.210 | 0.393 | 0.222 | 0.446 |
| 10000 | 3.726 | 7.163 | 4.694 | 10.861 | 2.780 | 4.369 | 2.313 | 4.485 |
| 100000 | 39.957 | 75.776 | 54.116 | 119.211 | 23.066 | 46.416 | 23.051 | 63.890 |
| 1000000 | 617.415 | 1126.830 | 1059.240 | 1788.750 | 355.751 | 474.466 | 402.924 | 720.571 |

## 2026-12-29, unrolled KD=3 banded solve

- Commit: `ea3f170393f2c6ace6f357c1c31f7e550818275a`
- Machine: cloud VM, Intel(R) Xeon(R) Processor, 4 logical CPUs
- Compiler: g++ 13.3.0, Release flags `-O3 -DNDEBUG -std=c++17`
- Build: raw solver (`SIEVE_USE_LAPACK=OFF`)
- Samples: 50 per case, one run
- Command: `./build/benchmarks/sieve_benchmarks --benchmark-samples 50 --benchmark-warmup-time 50`
- P-spline knot spacing: `h = 10`

The raw solver uses a hand-unrolled heptadiagonal Cholesky factor and solve for `KD = 3`. Solve counts are unchanged: 11 for Huber / HuberPSpline and 21 for HuberTukey / HuberTukeyPSpline.

HuberPSpline float N=10000, HuberTukeyPSpline double N=100000, both P-spline float N=1000000 cells, and the Whittaker N=100000 and N=1000000 cells were outlier-affected.

### Time per iteration (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double | HuberPSpline float | HuberTukeyPSpline float | HuberPSpline double | HuberTukeyPSpline double |
|---:|---|---|---|---|---|---|---|---|
| 1000 | 0.034 ± 0.002 | 0.034 ± 0.001 | 0.042 ± 0.001 | 0.042 ± 0.001 | 0.017 ± 0.001 | 0.018 ± 0.003 | 0.019 ± 0.001 | 0.020 ± 0.002 |
| 10000 | 0.340 ± 0.008 | 0.343 ± 0.009 | 0.431 ± 0.010 | 0.432 ± 0.003 | 0.189 ± 0.049 | 0.176 ± 0.008 | 0.188 ± 0.004 | 0.196 ± 0.004 |
| 100000 | 7.070 ± 2.786 | 4.985 ± 1.439 | 6.942 ± 2.923 | 4.803 ± 0.106 | 1.810 ± 0.021 | 1.842 ± 0.030 | 2.105 ± 0.068 | 2.456 ± 0.555 |
| 1000000 | 52.797 ± 7.041 | 57.130 ± 11.353 | 92.619 ± 17.347 | 85.918 ± 18.753 | 22.144 ± 4.602 | 22.793 ± 3.374 | 32.774 ± 1.643 | 35.791 ± 6.321 |

### Mean fit time (ms)

| N | Huber float | HuberTukey float | Huber double | HuberTukey double | HuberPSpline float | HuberTukeyPSpline float | HuberPSpline double | HuberTukeyPSpline double |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.374 | 0.713 | 0.458 | 0.888 | 0.189 | 0.387 | 0.205 | 0.410 |
| 10000 | 3.745 | 7.206 | 4.745 | 9.080 | 2.079 | 3.696 | 2.070 | 4.120 |
| 100000 | 77.767 | 104.686 | 76.362 | 100.854 | 19.911 | 38.683 | 23.155 | 51.581 |
| 1000000 | 580.766 | 1199.730 | 1018.810 | 1804.270 | 243.585 | 478.645 | 360.517 | 751.616 |


