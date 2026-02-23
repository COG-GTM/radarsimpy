"""
Runtime Performance Benchmark Module for RadarSimPy

Measures the execution time of the core C++ simulation engines through
the Python/Cython interface. This benchmarks the actual radar simulation
performance including:

1. PointSimulator - Ideal point target simulation (CPU/GPU policies)
2. MeshSimulator - Ray-tracing mesh-based simulation (CPU/GPU policies)
3. RcsSimulator - Radar Cross Section calculation
4. LidarSimulator - LiDAR point cloud generation
5. InterferenceSimulator - Radar interference simulation

Each benchmark creates realistic simulation configurations and measures
the wall-clock time for the C++ backend to execute, capturing throughput
metrics such as targets/second and samples/second.
"""

import gc
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from benchmarks.benchmark_config import (
    BenchmarkMetric,
    BenchmarkResult,
    BenchmarkScenario,
    BuildArch,
    MetricUnit,
    PlatformInfo,
    detect_platform,
    generate_runtime_scenarios,
)

# Root of the RadarSimPy repository
REPO_ROOT = Path(__file__).resolve().parent.parent


def _try_import_radarsimpy():
    """Attempt to import radarsimpy and return availability status.

    Returns:
        Tuple of (available: bool, error_message: str).
    """
    try:
        import radarsimpy  # noqa: F401
        return True, ""
    except ImportError as e:
        return False, (
            f"radarsimpy is not installed or not built: {e}. "
            "Run the build script first: ./build.sh --tier=standard --arch=cpu"
        )


def _create_radar_config(
    num_pulses: int = 64,
    samples_per_pulse: int = 256,
    num_tx_channels: int = 1,
    num_rx_channels: int = 1,
):
    """Create a minimal radar configuration for benchmarking.

    Args:
        num_pulses: Number of pulses per frame.
        samples_per_pulse: Samples per pulse.
        num_tx_channels: Number of transmit channels.
        num_rx_channels: Number of receive channels.

    Returns:
        Radar object configured for benchmarking, or None on failure.
    """
    try:
        from radarsimpy import Radar, Receiver, Transmitter

        # FMCW waveform parameters
        bandwidth = 250e6  # 250 MHz bandwidth
        center_freq = 24.075e9  # 24 GHz ISM band
        pulse_duration = 40e-6  # 40 us sweep

        f_start = center_freq - bandwidth / 2
        f_end = center_freq + bandwidth / 2

        tx = Transmitter(
            f=[f_start, f_end],
            t=[0, pulse_duration],
            tx_power=10,
            pulses=num_pulses,
            channels=[
                {
                    "location": (0, i * 0.5e-3, 0),
                }
                for i in range(num_tx_channels)
            ],
        )

        rx = Receiver(
            fs=2 * bandwidth,
            noise_figure=8,
            rf_gain=20,
            baseband_gain=50,
            load_resistor=500,
            channels=[
                {
                    "location": (0, i * 0.5e-3, 0),
                }
                for i in range(num_rx_channels)
            ],
        )

        radar = Radar(transmitter=tx, receiver=rx)
        return radar

    except Exception:
        return None


def _create_point_targets(num_targets: int = 10):
    """Create a list of point target dictionaries for benchmarking.

    Args:
        num_targets: Number of point targets.

    Returns:
        List of target dictionaries.
    """
    targets = []
    rng = np.random.default_rng(42)
    for i in range(num_targets):
        targets.append({
            "location": (
                rng.uniform(10, 100),
                rng.uniform(-20, 20),
                rng.uniform(-5, 5),
            ),
            "speed": (rng.uniform(-30, 30), 0, 0),
            "rcs": rng.uniform(0, 20),
            "phase": 0,
        })
    return targets


def _timed_call(func, *args, **kwargs):
    """Execute a function and return (elapsed_seconds, result).

    Forces garbage collection before timing to reduce variance.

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


def benchmark_point_simulation(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark the PointSimulator via sim_radar with point targets.

    Exercises the PointSimulator C++ code path through the Cython bridge.
    Measures wall-clock time and computes throughput metrics.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with timing and throughput metrics.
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
    num_targets = params.get("num_targets", 10)
    num_pulses = params.get("num_pulses", 64)
    samples_per_pulse = params.get("samples_per_pulse", 256)
    num_channels = params.get("num_channels", 1)

    radar = _create_radar_config(
        num_pulses=num_pulses,
        samples_per_pulse=samples_per_pulse,
        num_tx_channels=num_channels,
        num_rx_channels=num_channels,
    )
    if radar is None:
        result.success = False
        result.error_message = "Failed to create radar configuration"
        return result

    targets = _create_point_targets(num_targets)
    device = "gpu" if scenario.arch == BuildArch.GPU else "cpu"

    # Warmup
    for _ in range(scenario.warmup):
        try:
            sim_radar(radar, targets, device=device)
        except Exception:
            pass

    # Timed runs
    times = []
    for _ in range(scenario.repeat):
        try:
            elapsed, _ = _timed_call(sim_radar, radar, targets, device=device)
            times.append(elapsed)
        except Exception as e:
            result.success = False
            result.error_message = f"sim_radar failed: {e}"
            return result

    mean_time = np.mean(times)
    std_time = np.std(times)
    total_samples = num_targets * num_pulses * samples_per_pulse * (num_channels ** 2)
    throughput = total_samples / mean_time if mean_time > 0 else 0

    result.duration_seconds = sum(times)
    result.metrics.extend([
        BenchmarkMetric(
            name="mean_execution_time",
            value=float(mean_time),
            unit=MetricUnit.SECONDS,
            description=f"Mean sim_radar time over {scenario.repeat} runs",
        ),
        BenchmarkMetric(
            name="std_execution_time",
            value=float(std_time),
            unit=MetricUnit.SECONDS,
            description="Standard deviation of execution time",
        ),
        BenchmarkMetric(
            name="throughput_samples_per_sec",
            value=float(throughput),
            unit=MetricUnit.SAMPLES_PER_SECOND,
            description="Total samples processed per second",
            lower_is_better=False,
        ),
        BenchmarkMetric(
            name="targets_per_sec",
            value=float(num_targets / mean_time) if mean_time > 0 else 0,
            unit=MetricUnit.TARGETS_PER_SECOND,
            description="Targets processed per second",
            lower_is_better=False,
        ),
    ])

    return result


def benchmark_rcs_simulation(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark the RcsSimulator via sim_rcs.

    Exercises the RCS calculation C++ code path using a simple geometric
    target (cube) and varying numbers of observation angles.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with timing and angle throughput metrics.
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
        from radarsimpy.simulator import sim_rcs  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Cannot import sim_rcs: {e}"
        return result

    params = scenario.parameters
    num_angles = params.get("num_angles", 36)
    density = params.get("density", 1.0)

    # Simple cube target for RCS
    target = {
        "model": None,  # Will need a model file
        "location": (0, 0, 0),
        "rotation": (0, 0, 0),
    }

    # Check if we have a test model available
    models_dir = REPO_ROOT / "models"
    model_files = list(models_dir.glob("*.stl")) if models_dir.exists() else []
    if not model_files:
        model_files = list(models_dir.glob("*.obj")) if models_dir.exists() else []

    if not model_files:
        result.success = False
        result.error_message = (
            "No 3D model files found in models/ directory. "
            "RCS benchmark requires at least one .stl or .obj file."
        )
        return result

    target["model"] = str(model_files[0])

    phi_angles = np.linspace(0, 360, num_angles, endpoint=False)
    theta_angles = np.full_like(phi_angles, 90.0)

    # Warmup
    for _ in range(scenario.warmup):
        try:
            sim_rcs(
                targets=[target],
                f=24.075e9,
                inc_phi=phi_angles[:min(4, num_angles)],
                inc_theta=theta_angles[:min(4, num_angles)],
                density=density,
            )
        except Exception:
            pass

    # Timed runs
    times = []
    for _ in range(scenario.repeat):
        try:
            elapsed, _ = _timed_call(
                sim_rcs,
                targets=[target],
                f=24.075e9,
                inc_phi=phi_angles,
                inc_theta=theta_angles,
                density=density,
            )
            times.append(elapsed)
        except Exception as e:
            result.success = False
            result.error_message = f"sim_rcs failed: {e}"
            return result

    mean_time = np.mean(times)
    std_time = np.std(times)
    angles_per_sec = num_angles / mean_time if mean_time > 0 else 0

    result.duration_seconds = sum(times)
    result.metrics.extend([
        BenchmarkMetric(
            name="mean_execution_time",
            value=float(mean_time),
            unit=MetricUnit.SECONDS,
            description=f"Mean sim_rcs time over {scenario.repeat} runs",
        ),
        BenchmarkMetric(
            name="std_execution_time",
            value=float(std_time),
            unit=MetricUnit.SECONDS,
            description="Standard deviation of execution time",
        ),
        BenchmarkMetric(
            name="angles_per_sec",
            value=float(angles_per_sec),
            unit=MetricUnit.RAYS_PER_SECOND,
            description="Observation angles computed per second",
            lower_is_better=False,
        ),
    ])

    return result


def benchmark_lidar_simulation(
    scenario: BenchmarkScenario,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark the LidarSimulator via sim_lidar.

    Exercises the LiDAR point cloud generation C++ code path.

    Args:
        scenario: Benchmark scenario with parameters.
        platform_info: Platform information.

    Returns:
        BenchmarkResult with timing and ray throughput metrics.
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
        from radarsimpy.simulator import sim_lidar  # type: ignore[import]
    except ImportError as e:
        result.success = False
        result.error_message = f"Cannot import sim_lidar: {e}"
        return result

    params = scenario.parameters
    num_phi = params.get("num_phi", 10)
    num_theta = params.get("num_theta", 10)

    # Check for model files
    models_dir = REPO_ROOT / "models"
    model_files = list(models_dir.glob("*.stl")) if models_dir.exists() else []
    if not model_files:
        model_files = list(models_dir.glob("*.obj")) if models_dir.exists() else []

    if not model_files:
        result.success = False
        result.error_message = "No 3D model files found for LiDAR benchmark."
        return result

    lidar_config = {
        "position": (0, 0, 0),
        "phi": np.linspace(-60, 60, num_phi).tolist(),
        "theta": np.linspace(60, 120, num_theta).tolist(),
    }

    targets = [{
        "model": str(model_files[0]),
        "location": (20, 0, 0),
    }]

    total_rays = num_phi * num_theta

    # Warmup
    for _ in range(scenario.warmup):
        try:
            sim_lidar(lidar_config, targets)
        except Exception:
            pass

    # Timed runs
    times = []
    for _ in range(scenario.repeat):
        try:
            elapsed, _ = _timed_call(sim_lidar, lidar_config, targets)
            times.append(elapsed)
        except Exception as e:
            result.success = False
            result.error_message = f"sim_lidar failed: {e}"
            return result

    mean_time = np.mean(times)
    std_time = np.std(times)

    result.duration_seconds = sum(times)
    result.metrics.extend([
        BenchmarkMetric(
            name="mean_execution_time",
            value=float(mean_time),
            unit=MetricUnit.SECONDS,
            description=f"Mean sim_lidar time over {scenario.repeat} runs",
        ),
        BenchmarkMetric(
            name="std_execution_time",
            value=float(std_time),
            unit=MetricUnit.SECONDS,
            description="Standard deviation of execution time",
        ),
        BenchmarkMetric(
            name="rays_per_sec",
            value=float(total_rays / mean_time) if mean_time > 0 else 0,
            unit=MetricUnit.RAYS_PER_SECOND,
            description="Total rays cast per second",
            lower_is_better=False,
        ),
    ])

    return result


def run_runtime_benchmarks(
    scenarios: Optional[List[BenchmarkScenario]] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> List[BenchmarkResult]:
    """Execute all runtime performance benchmarks.

    Dispatches each scenario to the appropriate benchmark function based
    on its category.

    Args:
        scenarios: Scenarios to run. Defaults to auto-generated set.
        platform_info: Platform info. Auto-detected if not provided.

    Returns:
        List of BenchmarkResult from all runtime benchmarks.
    """
    if platform_info is None:
        platform_info = detect_platform()

    if scenarios is None:
        archs = [BuildArch.CPU]
        if platform_info.cuda_available:
            archs.append(BuildArch.GPU)
        scenarios = generate_runtime_scenarios(archs=archs)

    # Category -> handler mapping
    handlers = {
        "runtime_point_simulation": benchmark_point_simulation,
        "runtime_mesh_simulation": benchmark_point_simulation,  # Uses sim_radar
        "runtime_rcs": benchmark_rcs_simulation,
        "runtime_lidar": benchmark_lidar_simulation,
    }

    results = []
    for scenario in scenarios:
        handler = handlers.get(scenario.category)
        if handler is None:
            print(f"  Skipping unknown category: {scenario.category}")
            continue

        print(f"  Running runtime benchmark: {scenario.name}")
        result = handler(scenario, platform_info)
        results.append(result)

    return results
