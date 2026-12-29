# Benchmark log

This file is append-only. Newest entries go at the bottom. Do not rewrite older entries.

Each row is the Catch2 mean time of one `fit()` call. `ns / solve / sample` is that mean divided by the number of banded solves in the fit and by N:

- Huber: 1 initial Whittaker solve + 10 IRLS iterations = 11 solves
- HuberTukey: 1 initial Whittaker solve + 10 Huber iterations + 10 Tukey iterations = 21 solves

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

### Run 1

| case | mean / fit (ms) | std. dev. (ms) | ns / solve / sample | std. dev. |
|---|---:|---:|---:|---:|
| Huber float N=1000 | 0.674 | 1.786 | 61.28 | 162.33 |
| HuberTukey float N=1000 | 1.013 | 1.421 | 48.24 | 67.65 |
| Huber double N=1000 | 0.623 | 0.759 | 56.62 | 68.96 |
| HuberTukey double N=1000 | 0.994 | 0.067 | 47.35 | 3.18 |
| Huber float N=10000 | 4.241 | 0.108 | 38.55 | 0.98 |
| HuberTukey float N=10000 | 8.147 | 0.250 | 38.80 | 1.19 |
| Huber double N=10000 | 5.231 | 0.238 | 47.55 | 2.16 |
| HuberTukey double N=10000 | 9.985 | 0.338 | 47.55 | 1.61 |
| Huber float N=100000 | 44.936 | 2.820 | 40.85 | 2.56 |
| HuberTukey float N=100000 | 131.631 | 66.991 | 62.68 | 31.90 |
| Huber double N=100000 | 58.585 | 6.200 | 53.26 | 5.64 |
| HuberTukey double N=100000 | 120.871 | 16.739 | 57.56 | 7.97 |
| Huber float N=1000000 | 734.025 | 105.961 | 66.73 | 9.63 |
| HuberTukey float N=1000000 | 1409.070 | 227.026 | 67.10 | 10.81 |
| Huber double N=1000000 | 1046.310 | 178.955 | 95.12 | 16.27 |
| HuberTukey double N=1000000 | 2002.710 | 277.892 | 95.37 | 13.23 |

### Run 2

| case | mean / fit (ms) | std. dev. (ms) | ns / solve / sample | std. dev. |
|---|---:|---:|---:|---:|
| Huber float N=1000 | 0.418 | 0.033 | 37.99 | 2.99 |
| HuberTukey float N=1000 | 0.815 | 0.019 | 38.79 | 0.91 |
| Huber double N=1000 | 0.662 | 0.661 | 60.23 | 60.13 |
| HuberTukey double N=1000 | 1.200 | 1.413 | 57.16 | 67.29 |
| Huber float N=10000 | 4.358 | 0.746 | 39.62 | 6.78 |
| HuberTukey float N=10000 | 8.099 | 0.107 | 38.57 | 0.51 |
| Huber double N=10000 | 5.133 | 0.210 | 46.66 | 1.91 |
| HuberTukey double N=10000 | 10.055 | 0.628 | 47.88 | 2.99 |
| Huber float N=100000 | 44.375 | 2.009 | 40.34 | 1.83 |
| HuberTukey float N=100000 | 87.421 | 5.949 | 41.63 | 2.83 |
| Huber double N=100000 | 69.317 | 16.876 | 63.02 | 15.34 |
| HuberTukey double N=100000 | 112.289 | 3.447 | 53.47 | 1.64 |
| Huber float N=1000000 | 704.663 | 89.673 | 64.06 | 8.15 |
| HuberTukey float N=1000000 | 1357.260 | 150.559 | 64.63 | 7.17 |
| Huber double N=1000000 | 1119.620 | 251.467 | 101.78 | 22.86 |
| HuberTukey double N=1000000 | 1829.520 | 132.330 | 87.12 | 6.30 |
