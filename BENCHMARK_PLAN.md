# RadarSimPy C++ Performance Benchmark Plan

Comprehensive performance benchmark plan for the `radarsimcpp` C++ backend
in RadarSimPy. This document describes what is benchmarked, how to run the
benchmarks, the metrics collected, expected baselines, and reporting format.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [C++ Code Paths Benchmarked](#c-code-paths-benchmarked)
3. [Benchmark Categories](#benchmark-categories)
4. [Platform Matrix](#platform-matrix)
5. [How to Run](#how-to-run)
6. [Metrics & Units](#metrics--units)
7. [Expected Baseline Performance](#expected-baseline-performance)
8. [Results Format & Reporting](#results-format--reporting)
9. [CI Integration](#ci-integration)
10. [Framework Architecture](#framework-architecture)

---

## Architecture Overview

RadarSimPy uses a three-layer architecture:

```
Python API  -->  Cython Bridge (.pyx)  -->  C++ Backend (radarsimcpp)
```

The benchmark suite focuses on **Layer 3** (the C++ backend) and the
**Cython bridge** that invokes it, measuring:

- How long the C++ code takes to compile
- How fast the C++ simulation engines execute
- How much memory the C++ objects consume
- How well OpenMP/CUDA parallelization scales

---

## C++ Code Paths Benchmarked

### Simulation Engines

| Engine | C++ Class | Cython Entry Point | Description |
|--------|-----------|-------------------|-------------|
| Point Simulator | `PointSimulator<cpu_policy>` / `<gpu_policy>` | `cp_radarsimc.pyx` -> `sim_radar()` | Ideal point target simulation |
| Mesh Simulator | `MeshSimulator<cpu_policy>` / `<gpu_policy>` | `cp_radarsimc.pyx` -> `sim_radar()` | Ray-tracing mesh-based simulation |
| RCS Simulator | `RcsSimulator<cpu_policy>` | `cp_radarsimc.pyx` -> `sim_rcs()` | Radar Cross Section calculation |
| LiDAR Simulator | `LidarSimulator<cpu_policy>` | `cp_radarsimc.pyx` -> `sim_lidar()` | LiDAR point cloud generation |
| Interference Sim | `InterferenceSimulator<cpu_policy>` | `cp_radarsimc.pyx` -> `sim_interference()` | Radar interference simulation |

### Memory Management Paths

| Component | C++ Pattern | What Is Measured |
|-----------|-------------|-----------------|
| Radar object construction | `std::shared_ptr<Radar>` | Memory delta for shared_ptr lifecycle |
| Transmitter/Receiver | `std::shared_ptr<Transmitter>`, `std::shared_ptr<Receiver>` | Channel array allocation |
| Target management | `TargetsManager`, `PointsManager` (RAII) | Memory scaling with target count |
| Baseband buffers | `InitBaseband` + `Mem_Copy_Complex` | Buffer allocation for bb_real/bb_imag |
| Memory utilities | `Mem_Copy`, `Mem_Copy_Vec3` | Transfer overhead |

### Parallelization Paths

| Path | Backend | What Is Measured |
|------|---------|-----------------|
| `cpu_policy` execution | OpenMP `#pragma omp parallel for` | Thread scaling efficiency |
| `gpu_policy` execution | CUDA kernel dispatch | GPU vs CPU speedup ratio |

### Build System Paths

| Stage | Tool | What Is Measured |
|-------|------|-----------------|
| CMake configure | `cmake` | Dependency detection + build file generation |
| C++ compile | `cmake --build` | Object compilation + linking time |
| Full pipeline | `build.sh` / `build.bat` | End-to-end: CMake + C++ + Cython |

---

## Benchmark Categories

### 1. Compilation Benchmarks (`benchmark_compilation.py`)

Measures build system performance.

| Scenario | Description | Key Metric |
|----------|-------------|------------|
| `cmake_configure_{tier}_{arch}` | CMake configuration step | `cmake_configure_time` (s) |
| `cpp_compile_{tier}_{arch}` | C++ library compilation | `cpp_compile_time` (s) |
| `full_build_{tier}_{arch}` | Complete build pipeline | `full_build_time` (s) |

**Configurations tested:**
- Tiers: `free`, `standard`
- Architectures: `cpu`, `gpu` (where CUDA is available)

### 2. Runtime Benchmarks (`benchmark_runtime.py`)

Measures simulation engine execution performance.

| Scenario | Parameters | Key Metrics |
|----------|-----------|-------------|
| `point_sim_*` | num_targets (1-100), num_pulses (64-256) | `mean_execution_time`, `throughput_samples_per_sec` |
| `mesh_sim_*` | mesh_faces (8-500), density (0.5-2.0) | `mean_execution_time` |
| `rcs_sim_*` | num_angles (1-360) | `mean_execution_time`, `angles_per_sec` |
| `lidar_sim_*` | num_phi (10-50), num_theta (10-50) | `mean_execution_time`, `rays_per_sec` |

Each scenario uses warmup runs (default: 1) and timed repetitions (default: 3)
with GC disabled during measurement for precise timing.

### 3. Memory Benchmarks (`benchmark_memory.py`)

Measures memory consumption patterns.

| Scenario | Description | Key Metrics |
|----------|-------------|-------------|
| `mem_object_construction_*` | Radar system construction (shared_ptr) | `radar_construction_memory_delta_mb` |
| `mem_targets_*` | Target manager scaling (1-50 targets) | `memory_per_target_mb` |
| `mem_baseband_*` | Baseband buffer allocation (256-4096 samples) | `baseband_memory_delta_mb`, `actual_baseband_array_mb` |

Memory is measured via `/proc/self/status` (Linux) or `resource.getrusage` (macOS)
with forced GC before and after to isolate C++ allocations.

### 4. Parallelization Benchmarks (`benchmark_parallelization.py`)

Measures parallel efficiency.

| Scenario | Description | Key Metrics |
|----------|-------------|-------------|
| `omp_scaling_{N}t` | OpenMP with N threads (1, 2, 4, ..., max) | `mean_execution_time`, speedup, efficiency |
| `gpu_vs_cpu_*` | CUDA vs OpenMP comparison | `gpu_speedup` ratio |

**Scaling analysis** computed from thread sweep results:
- Speedup = T(1) / T(N)
- Efficiency = Speedup / N
- Serial fraction estimated via Amdahl's law

---

## Platform Matrix

| Platform | OS | Compiler | CUDA | Notes |
|----------|-----|---------|------|-------|
| Ubuntu 22.04 x64 | Linux | GCC-11 | 12, 13 | Primary CI target |
| Ubuntu 24.04 x64 | Linux | GCC-13 | 12, 13 | Secondary CI target |
| Windows x64 | Windows | MSVC 2022 | 13 | Release build |
| macOS Intel x64 | macOS | Clang (Xcode) | - | CPU only |
| macOS ARM64 | macOS | Clang (Xcode) | - | Apple Silicon, CPU only |

All platforms support Python 3.10 - 3.14.

---

## How to Run

### Prerequisites

1. Build RadarSimPy first:
   ```bash
   # Linux/macOS
   ./build.sh --tier=standard --arch=cpu --test=off

   # Windows
   build.bat --tier=standard --arch=cpu --test=off
   ```

2. Install benchmark dependencies:
   ```bash
   pip install numpy
   ```

### Running Benchmarks

```bash
# Run all benchmarks (from repository root)
python -m benchmarks.run_benchmarks

# Run a specific category
python -m benchmarks.run_benchmarks --category compilation
python -m benchmarks.run_benchmarks --category runtime
python -m benchmarks.run_benchmarks --category memory
python -m benchmarks.run_benchmarks --category parallelization

# Specify build tier and architecture
python -m benchmarks.run_benchmarks --tier standard --arch cpu
python -m benchmarks.run_benchmarks --tier both --arch both

# Custom repetitions and output
python -m benchmarks.run_benchmarks --repeat 5 --warmup 2 --output my_results.json

# List available scenarios without running them
python -m benchmarks.run_benchmarks --list
```

### Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--category` | `all` | `compilation`, `runtime`, `memory`, `parallelization`, or `all` |
| `--tier` | `standard` | `free`, `standard`, or `both` |
| `--arch` | `cpu` | `cpu`, `gpu`, or `both` |
| `--output` | auto-generated | JSON output file path |
| `--repeat` | (scenario default) | Override repetition count |
| `--warmup` | (scenario default) | Override warmup count |
| `--list` | - | List scenarios without executing |
| `--verbose` | - | Enable verbose output |

### Running Individual Modules

```python
from benchmarks.benchmark_config import detect_platform
from benchmarks.benchmark_compilation import run_compilation_benchmarks

platform_info = detect_platform()
results = run_compilation_benchmarks(platform_info=platform_info)
```

---

## Metrics & Units

| Metric | Unit | Direction | Description |
|--------|------|-----------|-------------|
| `cmake_configure_time` | s | lower is better | CMake configure step duration |
| `cpp_compile_time` | s | lower is better | C++ compilation duration |
| `full_build_time` | s | lower is better | End-to-end build time |
| `mean_execution_time` | s | lower is better | Mean simulation runtime |
| `std_execution_time` | s | lower is better | Standard deviation of runtime |
| `throughput_samples_per_sec` | samples/s | higher is better | Total samples processed per second |
| `targets_per_sec` | targets/s | higher is better | Targets processed per second |
| `angles_per_sec` | rays/s | higher is better | RCS angles computed per second |
| `rays_per_sec` | rays/s | higher is better | LiDAR rays cast per second |
| `radar_construction_memory_delta_mb` | MB | lower is better | Memory for radar object construction |
| `memory_per_target_mb` | MB | lower is better | Memory per point target |
| `baseband_memory_delta_mb` | MB | lower is better | Memory for baseband buffers |
| `process_peak_memory_mb` | MB | lower is better | Process RSS after operation |
| `num_threads` | count | - | OpenMP thread count used |
| `gpu_speedup` | x | higher is better | GPU/CPU speedup ratio |
| `estimated_serial_fraction` | x | lower is better | Amdahl's law serial fraction |

---

## Expected Baseline Performance

These baselines are approximate and depend heavily on hardware. The values
below are representative for a modern workstation (8-core, 32 GB RAM).

### Compilation (Linux, GCC-13, 8 cores)

| Scenario | Expected Time |
|----------|--------------|
| CMake configure (standard/cpu) | 5 - 15 s |
| C++ compile (standard/cpu, 8 jobs) | 30 - 120 s |
| Full build pipeline | 60 - 300 s |

### Runtime (Linux, GCC-13, standard tier, CPU)

| Scenario | Expected Time |
|----------|--------------|
| Point sim, 10 targets, 64 pulses | 0.1 - 1.0 s |
| Point sim, 100 targets, 256 pulses | 1.0 - 10.0 s |
| RCS, 36 angles | 0.5 - 5.0 s |
| LiDAR, 50x50 grid | 0.5 - 5.0 s |

### Memory

| Scenario | Expected Usage |
|----------|---------------|
| Radar object (4 TX + 4 RX channels) | 1 - 10 MB |
| 50 point targets simulation | 10 - 50 MB |
| Baseband buffer (64 pulses x 1024 samples) | 1 - 5 MB |

### Parallelization

| Threads | Expected Speedup | Expected Efficiency |
|---------|-----------------|-------------------|
| 1 | 1.0x | 100% |
| 2 | 1.6 - 2.0x | 80 - 100% |
| 4 | 2.5 - 3.8x | 63 - 95% |
| 8 | 3.5 - 7.0x | 44 - 88% |

GPU speedup (vs 8-core CPU): **5x - 50x** depending on problem size.

---

## Results Format & Reporting

### JSON Output Structure

Results are saved as JSON with the following structure:

```json
{
  "benchmark_suite": "radarsimpy_cpp_performance",
  "version": "0.1.0",
  "generated_at": "2026-02-23T20:00:00Z",
  "results": [
    {
      "scenario_name": "point_sim_standard_cpu_t10_p64",
      "category": "runtime_point_simulation",
      "tier": "standard",
      "arch": "cpu",
      "platform_info": {
        "os_name": "Linux",
        "os_version": "...",
        "architecture": "x86_64",
        "compiler_family": "gcc",
        "compiler_version": "13.2.0",
        "cpu_model": "...",
        "cpu_cores": 8,
        "total_ram_mb": 32768,
        "cuda_available": false,
        "cuda_version": null
      },
      "metrics": [
        {
          "name": "mean_execution_time",
          "value": 0.4523,
          "unit": "s",
          "description": "Mean sim_radar time over 3 runs",
          "lower_is_better": true
        }
      ],
      "timestamp": "2026-02-23T20:01:00Z",
      "duration_seconds": 1.357,
      "success": true,
      "error_message": ""
    }
  ]
}
```

### Console Summary

Running the benchmarks produces a summary table:

```
================================================================================
  RadarSimPy C++ Performance Benchmark Results
================================================================================

--- compilation ---
  [PASS] cmake_configure_standard_cpu (8.23s)
         cmake_configure_time: 8.2300 s (lower is better)

--- runtime_point_simulation ---
  [PASS] point_sim_standard_cpu_t10_p64 (1.36s)
         mean_execution_time: 0.4523 s (lower is better)
         throughput_samples_per_sec: 3624100.0000 samples/s (higher is better)

================================================================================
  Total: 15  |  Passed: 14  |  Failed: 1
================================================================================
```

### Comparing Results

Load and compare results programmatically:

```python
from benchmarks.benchmark_config import load_results

baseline = load_results("benchmark_results/baseline.json")
current = load_results("benchmark_results/results_latest.json")

# Compare mean execution times
for b, c in zip(baseline, current):
    if b["scenario_name"] == c["scenario_name"]:
        for bm, cm in zip(b["metrics"], c["metrics"]):
            if bm["name"] == cm["name"]:
                change = (cm["value"] - bm["value"]) / bm["value"] * 100
                print(f"{bm['name']}: {change:+.1f}%")
```

---

## CI Integration

The benchmark suite can be run in GitHub Actions via the provided workflow
at `.github/workflows/benchmark.yml`. It:

1. Builds RadarSimPy with `build.sh --tier=standard --arch=cpu`
2. Runs compilation and runtime benchmarks
3. Uploads JSON results as artifacts
4. Posts a summary to the workflow run

The workflow runs on:
- **Schedule**: Weekly (Monday 06:00 UTC)
- **Manual trigger**: `workflow_dispatch` with configurable category/tier/arch

---

## Framework Architecture

```
benchmarks/
  __init__.py                    # Package metadata (version)
  benchmark_config.py            # Platform detection, data classes, scenarios, I/O
  benchmark_compilation.py       # CMake + C++ compilation timing
  benchmark_runtime.py           # Simulation engine execution timing
  benchmark_memory.py            # Memory usage measurement
  benchmark_parallelization.py   # OpenMP scaling + GPU vs CPU
  run_benchmarks.py              # CLI entry point and orchestrator
```

### Design Principles

1. **Non-invasive**: Benchmarks do not modify the C++ backend or build system
2. **Graceful degradation**: Missing features (CUDA, model files) are reported
   as skipped rather than hard failures
3. **Reproducible**: Fixed random seeds (42), GC disabled during timing,
   configurable warmup and repetition counts
4. **Portable**: Works on Linux, macOS, and Windows with platform-specific
   memory measurement and compiler detection
5. **Extensible**: New scenarios are added by creating entries in the
   `generate_*_scenarios()` functions in `benchmark_config.py`
