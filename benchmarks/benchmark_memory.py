"""
Memory Usage Benchmark Module for RadarSimPy

Measures memory consumption patterns of the C++ backend including:

1. Object construction memory (Radar, Transmitter, Receiver with shared_ptr)
2. Target management memory scaling (TargetsManager, PointsManager with RAII)
3. Baseband buffer allocation (InitBaseband memory patterns)
4. Memory transfer utilities (Mem_Copy, Mem_Copy_Vec3, Mem_Copy_Complex)
5. Peak resident set size during simulation runs

These benchmarks validate the modern C++ memory management patterns
(std::shared_ptr, RAII) used in the radarsimcpp backend.
"""

import gc
import os
import platform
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
    generate_memory_scenarios,
)


def _get_process_memory_mb() -> float:
    """Get the current process resident set size in MB.

    Uses platform-specific methods to read memory usage.

    Returns:
        Resident set size in megabytes, or 0.0 if unavailable.
    """
    system = platform.system()

    if system == "Linux":
        try:
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            pass

    elif system == "Darwin":
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            return usage.ru_maxrss / (1024.0 * 1024.0)
        except (ImportError, AttributeError):
            pass

    # Fallback: try resource module on any platform
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # On Linux, ru_maxrss is in KB; on macOS it's in bytes
        if system == "Linux":
            return usage.ru_maxrss / 1024.0
        return usage.ru_maxrss / (1024.0 * 1024.0)
    except (ImportError, AttributeError):
        pass

    return 0.0


def _measure_memory_delta(func, *args, **kwargs):
    """Measure the memory increase caused by calling a function.

    Forces garbage collection before and after to get cleaner measurements.

    Args:
        func: Callable to measure.
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        Tuple of (memory_delta_mb, peak_mb, result).
    """
    gc.collect()
    gc.collect()
    mem_before = _get_process_memory_mb()

    result = func(*args, **kwargs)

    gc.collect()
    mem_after = _get_process_memory_mb()
    delta = max(0.0, mem_after - mem_before)

    return delta, mem_after, result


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


def benchmark_object_construction_memory(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark memory usage for core C++ object construction.

    Measures memory consumed when creating Radar, Transmitter, and Receiver
    objects through the Cython bridge. These objects use std::shared_ptr
    for lifecycle management.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with memory usage metrics.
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
        from radarsimpy import Radar, Receiver, Transmitter
    except ImportError as e:
        result.success = False
        result.error_message = f"Cannot import radar components: {e}"
        return result

    params = scenario.parameters
    num_channels = params.get("num_channels", 4)

    def create_radar_system():
        """Create a full radar system with multiple channels."""
        tx = Transmitter(
            f=[24e9 - 125e6, 24e9 + 125e6],
            t=[0, 40e-6],
            tx_power=10,
            pulses=64,
            channels=[
                {"location": (0, i * 0.5e-3, 0)}
                for i in range(num_channels)
            ],
        )
        rx = Receiver(
            fs=500e6,
            noise_figure=8,
            rf_gain=20,
            baseband_gain=50,
            load_resistor=500,
            channels=[
                {"location": (0, i * 0.5e-3, 0)}
                for i in range(num_channels)
            ],
        )
        radar = Radar(transmitter=tx, receiver=rx)
        return radar

    start = time.perf_counter()

    # Measure memory for single object creation
    delta_mb, peak_mb, radar_obj = _measure_memory_delta(create_radar_system)

    elapsed = time.perf_counter() - start
    result.duration_seconds = elapsed

    result.metrics.extend([
        BenchmarkMetric(
            name="radar_construction_memory_delta_mb",
            value=float(delta_mb),
            unit=MetricUnit.MEGABYTES,
            description=(
                f"Memory increase for Radar system construction "
                f"({num_channels} TX + {num_channels} RX channels)"
            ),
        ),
        BenchmarkMetric(
            name="process_peak_memory_mb",
            value=float(peak_mb),
            unit=MetricUnit.MEGABYTES,
            description="Process RSS after construction",
        ),
        BenchmarkMetric(
            name="construction_time",
            value=elapsed,
            unit=MetricUnit.SECONDS,
            description="Time to construct radar system objects",
        ),
    ])

    # Measure memory for batch construction (scaling test)
    def create_multiple():
        return [create_radar_system() for _ in range(10)]

    batch_delta, batch_peak, _ = _measure_memory_delta(create_multiple)
    result.metrics.append(BenchmarkMetric(
        name="batch_10x_memory_delta_mb",
        value=float(batch_delta),
        unit=MetricUnit.MEGABYTES,
        description="Memory increase for 10 radar system constructions",
    ))

    return result


def benchmark_target_management_memory(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark memory scaling for TargetsManager and PointsManager.

    Measures how memory usage scales with the number of targets added
    to the manager. Tests the RAII memory management of the C++ backend.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with memory scaling metrics.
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
        from radarsimpy import Radar, Receiver, Transmitter
        from radarsimpy.simulator import sim_radar  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Import failed: {e}"
        return result

    params = scenario.parameters
    num_targets = params.get("num_targets", 10)

    # Create radar
    tx = Transmitter(
        f=[24e9 - 125e6, 24e9 + 125e6],
        t=[0, 40e-6],
        tx_power=10,
        pulses=16,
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
    radar = Radar(transmitter=tx, receiver=rx)

    rng = np.random.default_rng(42)
    targets = [
        {
            "location": (rng.uniform(10, 100), rng.uniform(-20, 20), 0),
            "speed": (rng.uniform(-30, 30), 0, 0),
            "rcs": rng.uniform(0, 20),
            "phase": 0,
        }
        for _ in range(num_targets)
    ]

    start = time.perf_counter()

    def run_sim():
        return sim_radar(radar, targets, device="cpu")

    delta_mb, peak_mb, _ = _measure_memory_delta(run_sim)
    elapsed = time.perf_counter() - start
    result.duration_seconds = elapsed

    result.metrics.extend([
        BenchmarkMetric(
            name="simulation_memory_delta_mb",
            value=float(delta_mb),
            unit=MetricUnit.MEGABYTES,
            description=f"Memory increase for simulation with {num_targets} point targets",
        ),
        BenchmarkMetric(
            name="memory_per_target_mb",
            value=float(delta_mb / num_targets) if num_targets > 0 else 0,
            unit=MetricUnit.MEGABYTES,
            description="Estimated memory per point target",
        ),
        BenchmarkMetric(
            name="process_peak_memory_mb",
            value=float(peak_mb),
            unit=MetricUnit.MEGABYTES,
            description="Process RSS after simulation",
        ),
    ])

    return result


def benchmark_baseband_buffer_memory(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark memory for baseband buffer allocation.

    Measures memory consumed by the baseband data buffers (bb_real, bb_imag)
    which are the primary output of the simulation engine.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with buffer memory metrics.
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
        from radarsimpy import Radar, Receiver, Transmitter
        from radarsimpy.simulator import sim_radar  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Import failed: {e}"
        return result

    params = scenario.parameters
    samples = params.get("samples_per_pulse", 256)
    num_pulses = params.get("num_pulses", 64)

    # Calculate expected buffer size
    expected_buffer_bytes = 1 * 1 * num_pulses * samples * 8 * 2  # complex double
    expected_buffer_mb = expected_buffer_bytes / (1024 * 1024)

    tx = Transmitter(
        f=[24e9 - 125e6, 24e9 + 125e6],
        t=[0, 40e-6],
        tx_power=10,
        pulses=num_pulses,
        channels=[{"location": (0, 0, 0)}],
    )
    rx = Receiver(
        fs=2 * 250e6,
        noise_figure=8,
        rf_gain=20,
        baseband_gain=50,
        load_resistor=500,
        channels=[{"location": (0, 0, 0)}],
    )
    radar = Radar(transmitter=tx, receiver=rx)

    targets = [{
        "location": (50, 0, 0),
        "speed": (0, 0, 0),
        "rcs": 10,
        "phase": 0,
    }]

    start = time.perf_counter()

    def run_sim():
        return sim_radar(radar, targets, device="cpu")

    delta_mb, peak_mb, sim_result = _measure_memory_delta(run_sim)
    elapsed = time.perf_counter() - start
    result.duration_seconds = elapsed

    # Measure actual baseband array size
    actual_bb_mb = 0.0
    if sim_result and "baseband" in sim_result:
        actual_bb_mb = sim_result["baseband"].nbytes / (1024 * 1024)

    result.metrics.extend([
        BenchmarkMetric(
            name="baseband_memory_delta_mb",
            value=float(delta_mb),
            unit=MetricUnit.MEGABYTES,
            description=f"Memory increase for {num_pulses} pulses x {samples} samples",
        ),
        BenchmarkMetric(
            name="expected_buffer_mb",
            value=float(expected_buffer_mb),
            unit=MetricUnit.MEGABYTES,
            description="Expected baseband buffer size (complex double)",
            lower_is_better=False,
        ),
        BenchmarkMetric(
            name="actual_baseband_array_mb",
            value=float(actual_bb_mb),
            unit=MetricUnit.MEGABYTES,
            description="Actual baseband numpy array size",
            lower_is_better=False,
        ),
        BenchmarkMetric(
            name="process_peak_memory_mb",
            value=float(peak_mb),
            unit=MetricUnit.MEGABYTES,
            description="Process RSS after simulation",
        ),
    ])

    return result


def run_memory_benchmarks(
    scenarios: Optional[List[BenchmarkScenario]] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> List[BenchmarkResult]:
    """Execute all memory usage benchmarks.

    Args:
        scenarios: Scenarios to run. Defaults to auto-generated set.
        platform_info: Platform info. Auto-detected if not provided.

    Returns:
        List of BenchmarkResult from all memory benchmarks.
    """
    if platform_info is None:
        platform_info = detect_platform()

    if scenarios is None:
        scenarios = generate_memory_scenarios()

    handlers = {
        "memory_object_construction": benchmark_object_construction_memory,
        "memory_target_management": benchmark_target_management_memory,
        "memory_baseband_buffer": benchmark_baseband_buffer_memory,
    }

    results = []
    for scenario in scenarios:
        handler = handlers.get(scenario.category)
        if handler is None:
            print(f"  Skipping unknown category: {scenario.category}")
            continue

        print(f"  Running memory benchmark: {scenario.name}")
        result = handler(scenario, platform_info)
        results.append(result)

    return results
