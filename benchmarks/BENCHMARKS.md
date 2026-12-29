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
