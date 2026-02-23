"""
Parallelization Efficiency Benchmark Module for RadarSimPy

Measures the parallelization efficiency of the C++ backend including:

1. OpenMP thread scaling - How performance scales with thread count
2. GPU vs CPU comparison - CUDA acceleration speedup ratios
3. Execution policy overhead - cpu_policy vs gpu_policy dispatch cost
4. Amdahl's law analysis - Serial vs parallel fraction estimation

The C++ backend uses template-based execution policies (cpu_policy and
gpu_policy) for dispatching simulation work to OpenMP threads or CUDA
kernels respectively. These benchmarks characterize the efficiency of
both parallelization strategies.
"""

import gc
import os
import time
from typing import List, Optional

import numpy as np

from benchmarks.benchmark_config import (
    BenchmarkMetric,
    BenchmarkResult,
    BenchmarkScenario,
    BuildArch,
    BuildTier,
    MetricUnit,
    PlatformInfo,
    detect_platform,
    generate_parallelization_scenarios,
)


def _try_import_radarsimpy():
    """Attempt to import radarsimpy.

    Returns:
        Tuple of (available: bool, error_message: str).
    """
    try:
        import radarsimpy  # noqa: F401
        return True, ""
    except ImportError as e:
        return False, f"radarsimpy not available: {e}"


def _create_benchmark_radar(num_pulses: int = 256, samples_per_pulse: int = 256):
    """Create a radar configuration for parallelization benchmarks.

    Uses a moderately sized configuration to ensure enough work for
    parallel threads to be effective.

    Args:
        num_pulses: Number of pulses per frame.
        samples_per_pulse: Samples per pulse.

    Returns:
        Radar object or None on failure.
    """
    try:
        from radarsimpy import Radar, Receiver, Transmitter

        tx = Transmitter(
            f=[24e9 - 125e6, 24e9 + 125e6],
            t=[0, 40e-6],
            tx_power=10,
            pulses=num_pulses,
            channels=[{"location": (0, 0, 0)}],
        )
        rx = Receiver(
            fs=500e6,
            noise_figure=8,
            rf_gain=20,
            baseband_gain=50,
            load_resistor=500,
            channels=[{"location": (0, 0, 0)}],
        )
        return Radar(transmitter=tx, receiver=rx)
    except Exception:
        return None


def _create_targets(num_targets: int = 50):
    """Create point targets distributed in 3D space.

    Args:
        num_targets: Number of targets.

    Returns:
        List of target dictionaries.
    """
    rng = np.random.default_rng(42)
    return [
        {
            "location": (
                rng.uniform(10, 100),
                rng.uniform(-30, 30),
                rng.uniform(-10, 10),
            ),
            "speed": (rng.uniform(-30, 30), 0, 0),
            "rcs": rng.uniform(0, 20),
            "phase": 0,
        }
        for _ in range(num_targets)
    ]


def _timed_call(func, *args, **kwargs):
    """Execute a function with precise timing.

    Args:
        func: Callable to time.
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        Tuple of (elapsed_seconds, function_result).
    """
    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()
    return elapsed, result


def benchmark_openmp_scaling(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark OpenMP thread scaling for the C++ simulation engine.

    Controls the number of OpenMP threads via the OMP_NUM_THREADS
    environment variable and measures how simulation time scales.
    Computes parallel efficiency and speedup metrics.

    The PointSimulator and MeshSimulator both use OpenMP pragmas
    for loop parallelization when using cpu_policy.

    Args:
        scenario: Benchmark scenario with num_threads parameter.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with scaling metrics.
    """
    result = BenchmarkResult(
        scenario_name=scenario.name,
        category=scenario.category,
        tier=scenario.tier,
        arch=scenario.arch,
        platform_info=platform_info,
    )

    available, err_msg = _try_import_radarsimpy()
    if not available:
        result.success = False
        result.error_message = err_msg
        return result

    try:
        from radarsimpy.simulator import sim_radar  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Cannot import sim_radar: {e}"
        return result

    params = scenario.parameters
    num_threads = params.get("num_threads", 1)
    num_targets = params.get("num_targets", 50)
    num_pulses = params.get("num_pulses", 256)
    samples_per_pulse = params.get("samples_per_pulse", 256)

    radar = _create_benchmark_radar(num_pulses, samples_per_pulse)
    if radar is None:
        result.success = False
        result.error_message = "Failed to create radar configuration"
        return result

    targets = _create_targets(num_targets)

    # Set OpenMP thread count
    original_threads = os.environ.get("OMP_NUM_THREADS", "")
    os.environ["OMP_NUM_THREADS"] = str(num_threads)

    try:
        # Warmup
        for _ in range(scenario.warmup):
            try:
                sim_radar(radar, targets, device="cpu")
            except Exception:
                pass

        # Timed runs
        times = []
        for _ in range(scenario.repeat):
            try:
                elapsed, _ = _timed_call(sim_radar, radar, targets, device="cpu")
                times.append(elapsed)
            except Exception as e:
                result.success = False
                result.error_message = f"sim_radar failed with {num_threads} threads: {e}"
                return result

        mean_time = np.mean(times)
        std_time = np.std(times)

        result.duration_seconds = sum(times)
        result.metrics.extend([
            BenchmarkMetric(
                name="num_threads",
                value=float(num_threads),
                unit=MetricUnit.COUNT,
                description="Number of OpenMP threads used",
                lower_is_better=False,
            ),
            BenchmarkMetric(
                name="mean_execution_time",
                value=float(mean_time),
                unit=MetricUnit.SECONDS,
                description=f"Mean sim_radar time with {num_threads} threads",
            ),
            BenchmarkMetric(
                name="std_execution_time",
                value=float(std_time),
                unit=MetricUnit.SECONDS,
                description="Standard deviation of execution time",
            ),
        ])

    finally:
        # Restore original OMP_NUM_THREADS
        if original_threads:
            os.environ["OMP_NUM_THREADS"] = original_threads
        else:
            os.environ.pop("OMP_NUM_THREADS", None)

    return result


def benchmark_gpu_vs_cpu(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark GPU (CUDA) vs CPU (OpenMP) performance comparison.

    Runs the same simulation using both device="gpu" and device="cpu"
    to measure the CUDA acceleration speedup ratio. This tests the
    gpu_policy vs cpu_policy execution paths in the C++ backend.

    Args:
        scenario: Benchmark scenario.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with GPU/CPU comparison metrics.
    """
    result = BenchmarkResult(
        scenario_name=scenario.name,
        category=scenario.category,
        tier=scenario.tier,
        arch=scenario.arch,
        platform_info=platform_info,
    )

    if not platform_info.cuda_available:
        result.success = False
        result.error_message = (
            "CUDA is not available on this system. GPU benchmarks require "
            "a CUDA-capable GPU and a GPU-compiled build of radarsimpy."
        )
        return result

    available, err_msg = _try_import_radarsimpy()
    if not available:
        result.success = False
        result.error_message = err_msg
        return result

    try:
        from radarsimpy.simulator import sim_radar  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Cannot import sim_radar: {e}"
        return result

    params = scenario.parameters
    num_targets = params.get("num_targets", 100)
    num_pulses = params.get("num_pulses", 256)
    samples_per_pulse = params.get("samples_per_pulse", 1024)

    radar = _create_benchmark_radar(num_pulses, samples_per_pulse)
    if radar is None:
        result.success = False
        result.error_message = "Failed to create radar configuration"
        return result

    targets = _create_targets(num_targets)

    # Benchmark CPU
    cpu_times = []
    for _ in range(scenario.warmup):
        try:
            sim_radar(radar, targets, device="cpu")
        except Exception:
            pass
    for _ in range(scenario.repeat):
        try:
            elapsed, _ = _timed_call(sim_radar, radar, targets, device="cpu")
            cpu_times.append(elapsed)
        except Exception as e:
            result.success = False
            result.error_message = f"CPU sim_radar failed: {e}"
            return result

    # Benchmark GPU
    gpu_times = []
    for _ in range(scenario.warmup):
        try:
            sim_radar(radar, targets, device="gpu")
        except Exception:
            pass
    for _ in range(scenario.repeat):
        try:
            elapsed, _ = _timed_call(sim_radar, radar, targets, device="gpu")
            gpu_times.append(elapsed)
        except Exception as e:
            result.success = False
            result.error_message = f"GPU sim_radar failed: {e}"
            return result

    mean_cpu = np.mean(cpu_times)
    mean_gpu = np.mean(gpu_times)
    speedup = mean_cpu / mean_gpu if mean_gpu > 0 else 0

    result.duration_seconds = sum(cpu_times) + sum(gpu_times)
    result.metrics.extend([
        BenchmarkMetric(
            name="cpu_mean_time",
            value=float(mean_cpu),
            unit=MetricUnit.SECONDS,
            description="Mean execution time on CPU",
        ),
        BenchmarkMetric(
            name="gpu_mean_time",
            value=float(mean_gpu),
            unit=MetricUnit.SECONDS,
            description="Mean execution time on GPU",
        ),
        BenchmarkMetric(
            name="gpu_speedup",
            value=float(speedup),
            unit=MetricUnit.RATIO,
            description="GPU speedup ratio (CPU_time / GPU_time)",
            lower_is_better=False,
        ),
    ])

    return result


def compute_scaling_analysis(
    thread_results: List[BenchmarkResult],
) -> List[BenchmarkMetric]:
    """Compute OpenMP scaling analysis from thread-sweep results.

    Calculates speedup, efficiency, and estimates serial fraction
    using Amdahl's law from a series of benchmark results with
    increasing thread counts.

    Args:
        thread_results: Results from benchmark_openmp_scaling at different
            thread counts, sorted by thread count ascending.

    Returns:
        List of analysis metrics.
    """
    analysis_metrics = []

    if not thread_results or len(thread_results) < 2:
        return analysis_metrics

    # Extract (threads, time) pairs
    data = []
    for r in thread_results:
        threads = None
        exec_time = None
        for m in r.metrics:
            if m.name == "num_threads":
                threads = int(m.value)
            elif m.name == "mean_execution_time":
                exec_time = m.value
        if threads is not None and exec_time is not None:
            data.append((threads, exec_time))

    if len(data) < 2:
        return analysis_metrics

    data.sort(key=lambda x: x[0])
    baseline_threads, baseline_time = data[0]

    for threads, exec_time in data:
        speedup = baseline_time / exec_time if exec_time > 0 else 0
        efficiency = speedup / threads if threads > 0 else 0

        analysis_metrics.append(BenchmarkMetric(
            name=f"speedup_{threads}t",
            value=float(speedup),
            unit=MetricUnit.RATIO,
            description=f"Speedup with {threads} threads vs {baseline_threads}",
            lower_is_better=False,
        ))
        analysis_metrics.append(BenchmarkMetric(
            name=f"efficiency_{threads}t",
            value=float(efficiency),
            unit=MetricUnit.RATIO,
            description=f"Parallel efficiency at {threads} threads",
            lower_is_better=False,
        ))

    # Estimate serial fraction (Amdahl's law: S = 1 / (f + (1-f)/p))
    # where f = serial fraction, p = threads, S = speedup
    max_threads, max_time = data[-1]
    max_speedup = baseline_time / max_time if max_time > 0 else 1
    if max_speedup > 1 and max_threads > 1:
        serial_fraction = (1 / max_speedup - 1 / max_threads) / (1 - 1 / max_threads)
        serial_fraction = max(0.0, min(1.0, serial_fraction))
        analysis_metrics.append(BenchmarkMetric(
            name="estimated_serial_fraction",
            value=float(serial_fraction),
            unit=MetricUnit.RATIO,
            description="Estimated serial fraction (Amdahl's law)",
        ))

    return analysis_metrics


def run_parallelization_benchmarks(
    scenarios: Optional[List[BenchmarkScenario]] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> List[BenchmarkResult]:
    """Execute all parallelization efficiency benchmarks.

    Args:
        scenarios: Scenarios to run. Defaults to auto-generated set.
        platform_info: Platform info. Auto-detected if not provided.

    Returns:
        List of BenchmarkResult from all parallelization benchmarks.
    """
    if platform_info is None:
        platform_info = detect_platform()

    if scenarios is None:
        archs = [BuildArch.CPU]
        if platform_info.cuda_available:
            archs.append(BuildArch.GPU)
        scenarios = generate_parallelization_scenarios(archs=archs)

    handlers = {
        "parallelization_openmp": benchmark_openmp_scaling,
        "parallelization_gpu_vs_cpu": benchmark_gpu_vs_cpu,
    }

    results = []
    omp_results = []

    for scenario in scenarios:
        handler = handlers.get(scenario.category)
        if handler is None:
            print(f"  Skipping unknown category: {scenario.category}")
            continue

        print(f"  Running parallelization benchmark: {scenario.name}")
        result = handler(scenario, platform_info)
        results.append(result)

        if scenario.category == "parallelization_openmp" and result.success:
            omp_results.append(result)

    # Compute scaling analysis across all OpenMP results
    if len(omp_results) >= 2:
        analysis = compute_scaling_analysis(omp_results)
        if analysis:
            # Create a summary result for the scaling analysis
            summary = BenchmarkResult(
                scenario_name="openmp_scaling_analysis",
                category="parallelization_openmp_analysis",
                tier=BuildTier.STANDARD,
                arch=BuildArch.CPU,
                platform_info=platform_info,
                metrics=analysis,
            )
            results.append(summary)

    return results
