"""
Compilation Time Benchmark Module for RadarSimPy

Measures the time taken to compile the radarsimcpp C++ backend and
Cython extensions across different build configurations. This covers:

1. CMake configuration time
2. C++ library compilation time (libradarsimcpp)
3. Cython extension compilation time
4. Full end-to-end build pipeline time

These benchmarks exercise the build system defined in setup.py and
build.sh / build.bat, capturing how compiler choice (GCC/Clang/MSVC),
build tier (free/standard), and architecture (CPU/GPU) affect build times.
"""

import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from benchmarks.benchmark_config import (
    BenchmarkMetric,
    BenchmarkResult,
    BenchmarkScenario,
    BuildArch,
    BuildTier,
    MetricUnit,
    PlatformInfo,
    detect_platform,
    generate_compilation_scenarios,
)

# Root of the RadarSimPy repository
REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_build_script() -> Path:
    """Return the platform-appropriate build script path."""
    system = platform.system()
    if system == "Windows":
        return REPO_ROOT / "build.bat"
    return REPO_ROOT / "build.sh"


def _run_timed(
    cmd: List[str],
    cwd: Path,
    env: Optional[dict] = None,
    timeout: int = 1800,
) -> tuple:
    """Run a command and return (elapsed_seconds, returncode, stdout, stderr).

    Args:
        cmd: Command and arguments to execute.
        cwd: Working directory.
        env: Optional environment variable overrides.
        timeout: Maximum seconds to wait.

    Returns:
        Tuple of (elapsed_seconds, returncode, stdout, stderr).
    """
    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    start = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            env=run_env,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - start
        return elapsed, result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - start
        return elapsed, -1, "", f"Command timed out after {timeout}s"


def benchmark_cmake_configure(
    tier: BuildTier,
    arch: BuildArch,
    platform_info: PlatformInfo,
    source_dir: Optional[Path] = None,
) -> BenchmarkResult:
    """Benchmark the CMake configuration step for radarsimcpp.

    Measures the time taken for CMake to configure the C++ backend build,
    including dependency detection, compiler flag setup, and build file
    generation.

    Args:
        tier: Build tier (free or standard).
        arch: Build architecture (cpu or gpu).
        platform_info: Detected platform information.
        source_dir: Path to radarsimcpp source. Defaults to src/radarsimcpp.

    Returns:
        BenchmarkResult with cmake_configure_time metric.
    """
    scenario_name = f"cmake_configure_{tier.value}_{arch.value}"
    result = BenchmarkResult(
        scenario_name=scenario_name,
        category="compilation",
        tier=tier,
        arch=arch,
        platform_info=platform_info,
    )

    if source_dir is None:
        source_dir = REPO_ROOT / "src" / "radarsimcpp"

    if not source_dir.exists():
        result.success = False
        result.error_message = (
            f"radarsimcpp source directory not found at {source_dir}. "
            "Ensure the git submodule is initialized: git submodule update --init"
        )
        return result

    cmake_lists = source_dir / "CMakeLists.txt"
    if not cmake_lists.exists():
        result.success = False
        result.error_message = (
            f"CMakeLists.txt not found in {source_dir}. "
            "The radarsimcpp submodule may not be properly checked out."
        )
        return result

    # Create a temporary build directory
    with tempfile.TemporaryDirectory(prefix="radarsimpy_bench_") as build_dir:
        cmake_args = [
            "cmake",
            str(source_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ]

        if tier == BuildTier.FREE:
            cmake_args.append("-DFREE_TIER=ON")

        if arch == BuildArch.GPU:
            cmake_args.append("-DUSE_CUDA=ON")

        start = time.perf_counter()
        elapsed, returncode, stdout, stderr = _run_timed(
            cmake_args, cwd=Path(build_dir), timeout=300
        )

        result.duration_seconds = elapsed
        result.metrics.append(BenchmarkMetric(
            name="cmake_configure_time",
            value=elapsed,
            unit=MetricUnit.SECONDS,
            description="Time to run CMake configure step",
        ))

        if returncode != 0:
            result.success = False
            result.error_message = f"CMake configure failed (rc={returncode}): {stderr[-500:]}"

    return result


def benchmark_cpp_compile(
    tier: BuildTier,
    arch: BuildArch,
    platform_info: PlatformInfo,
    jobs: Optional[int] = None,
    source_dir: Optional[Path] = None,
) -> BenchmarkResult:
    """Benchmark the C++ library compilation step.

    Measures the time to compile the radarsimcpp shared library from
    the configured CMake build. This is the core C++ compilation step
    that produces libradarsimcpp.so / .dylib / .dll.

    Args:
        tier: Build tier.
        arch: Build architecture.
        platform_info: Detected platform information.
        jobs: Number of parallel build jobs. Defaults to CPU count.
        source_dir: Path to radarsimcpp source.

    Returns:
        BenchmarkResult with cpp_compile_time and related metrics.
    """
    scenario_name = f"cpp_compile_{tier.value}_{arch.value}"
    result = BenchmarkResult(
        scenario_name=scenario_name,
        category="compilation",
        tier=tier,
        arch=arch,
        platform_info=platform_info,
    )

    if source_dir is None:
        source_dir = REPO_ROOT / "src" / "radarsimcpp"

    if not source_dir.exists() or not (source_dir / "CMakeLists.txt").exists():
        result.success = False
        result.error_message = "radarsimcpp source not found. Initialize the submodule."
        return result

    if jobs is None:
        jobs = os.cpu_count() or 4

    with tempfile.TemporaryDirectory(prefix="radarsimpy_bench_") as build_dir:
        build_path = Path(build_dir)

        # Configure
        cmake_args = [
            "cmake", str(source_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if tier == BuildTier.FREE:
            cmake_args.append("-DFREE_TIER=ON")
        if arch == BuildArch.GPU:
            cmake_args.append("-DUSE_CUDA=ON")

        _, rc, _, stderr = _run_timed(cmake_args, cwd=build_path, timeout=300)
        if rc != 0:
            result.success = False
            result.error_message = f"CMake configure failed: {stderr[-500:]}"
            return result

        # Build
        build_cmd = ["cmake", "--build", ".", "--config", "Release", "-j", str(jobs)]
        elapsed, rc, stdout, stderr = _run_timed(
            build_cmd, cwd=build_path, timeout=900
        )

        result.duration_seconds = elapsed
        result.metrics.append(BenchmarkMetric(
            name="cpp_compile_time",
            value=elapsed,
            unit=MetricUnit.SECONDS,
            description=f"C++ compilation time with {jobs} parallel jobs",
        ))
        result.metrics.append(BenchmarkMetric(
            name="cpp_compile_jobs",
            value=float(jobs),
            unit=MetricUnit.COUNT,
            description="Number of parallel compilation jobs",
            lower_is_better=False,
        ))

        if rc != 0:
            result.success = False
            result.error_message = f"C++ build failed (rc={rc}): {stderr[-500:]}"

    return result


def benchmark_full_build(
    tier: BuildTier,
    arch: BuildArch,
    platform_info: PlatformInfo,
) -> BenchmarkResult:
    """Benchmark the full end-to-end build pipeline.

    Runs the complete build script (build.sh or build.bat) which includes:
    1. CMake configure
    2. C++ library compilation
    3. Library copying
    4. Cython extension compilation via setup.py

    Args:
        tier: Build tier.
        arch: Build architecture.
        platform_info: Detected platform information.

    Returns:
        BenchmarkResult with full_build_time metric.
    """
    scenario_name = f"full_build_{tier.value}_{arch.value}"
    result = BenchmarkResult(
        scenario_name=scenario_name,
        category="compilation",
        tier=tier,
        arch=arch,
        platform_info=platform_info,
    )

    build_script = _find_build_script()
    if not build_script.exists():
        result.success = False
        result.error_message = f"Build script not found at {build_script}"
        return result

    system = platform.system()
    if system == "Windows":
        cmd = [str(build_script), f"--tier={tier.value}", f"--arch={arch.value}", "--test=off"]
    else:
        cmd = ["bash", str(build_script), f"--tier={tier.value}", f"--arch={arch.value}", "--test=off"]

    elapsed, rc, stdout, stderr = _run_timed(
        cmd, cwd=REPO_ROOT, timeout=1800
    )

    result.duration_seconds = elapsed
    result.metrics.append(BenchmarkMetric(
        name="full_build_time",
        value=elapsed,
        unit=MetricUnit.SECONDS,
        description="Complete build pipeline time (CMake + C++ + Cython)",
    ))

    if rc != 0:
        result.success = False
        result.error_message = f"Full build failed (rc={rc}): {stderr[-500:]}"

    return result


def run_compilation_benchmarks(
    scenarios: Optional[List[BenchmarkScenario]] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> List[BenchmarkResult]:
    """Execute all compilation benchmarks.

    Args:
        scenarios: Scenarios to run. Defaults to auto-generated set.
        platform_info: Platform info. Auto-detected if not provided.

    Returns:
        List of BenchmarkResult from all compilation benchmarks.
    """
    if platform_info is None:
        platform_info = detect_platform()

    if scenarios is None:
        archs = [BuildArch.CPU]
        if platform_info.cuda_available:
            archs.append(BuildArch.GPU)
        scenarios = generate_compilation_scenarios(archs=archs)

    results = []
    for scenario in scenarios:
        print(f"  Running compilation benchmark: {scenario.name}")

        # CMake configure benchmark
        result = benchmark_cmake_configure(
            tier=scenario.tier,
            arch=scenario.arch,
            platform_info=platform_info,
        )
        results.append(result)

        # C++ compile benchmark
        result = benchmark_cpp_compile(
            tier=scenario.tier,
            arch=scenario.arch,
            platform_info=platform_info,
        )
        results.append(result)

    return results
