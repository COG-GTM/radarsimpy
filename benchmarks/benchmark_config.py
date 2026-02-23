"""
Benchmark Configuration Module for RadarSimPy

Provides platform detection, build configuration management, metric definitions,
and scenario generation for the C++ performance benchmark suite.

This module centralizes all configuration needed to run benchmarks across
different platforms (Linux/macOS/Windows), compilers (GCC/Clang/MSVC),
build tiers (free/standard), and architectures (CPU/GPU).
"""

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class BuildTier(Enum):
    """Build tier determines feature availability."""
    FREE = "free"
    STANDARD = "standard"


class BuildArch(Enum):
    """Build architecture determines parallelization backend."""
    CPU = "cpu"
    GPU = "gpu"


class CompilerFamily(Enum):
    """Compiler family used for the C++ backend."""
    GCC = "gcc"
    CLANG = "clang"
    MSVC = "msvc"
    UNKNOWN = "unknown"


class MetricUnit(Enum):
    """Units for benchmark metrics."""
    SECONDS = "s"
    MILLISECONDS = "ms"
    MEGABYTES = "MB"
    RATIO = "x"
    COUNT = "count"
    SAMPLES_PER_SECOND = "samples/s"
    TARGETS_PER_SECOND = "targets/s"
    RAYS_PER_SECOND = "rays/s"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PlatformInfo:
    """Detected platform and toolchain information."""
    os_name: str
    os_version: str
    architecture: str
    compiler_family: CompilerFamily
    compiler_version: str
    compiler_path: str
    cmake_version: str
    python_version: str
    cpu_model: str
    cpu_cores: int
    total_ram_mb: int
    cuda_available: bool
    cuda_version: Optional[str]
    cuda_device: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize platform info to a dictionary."""
        return {
            "os_name": self.os_name,
            "os_version": self.os_version,
            "architecture": self.architecture,
            "compiler_family": self.compiler_family.value,
            "compiler_version": self.compiler_version,
            "compiler_path": self.compiler_path,
            "cmake_version": self.cmake_version,
            "python_version": self.python_version,
            "cpu_model": self.cpu_model,
            "cpu_cores": self.cpu_cores,
            "total_ram_mb": self.total_ram_mb,
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "cuda_device": self.cuda_device,
        }


@dataclass
class BenchmarkMetric:
    """A single measured metric from a benchmark run."""
    name: str
    value: float
    unit: MetricUnit
    description: str = ""
    lower_is_better: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit.value,
            "description": self.description,
            "lower_is_better": self.lower_is_better,
        }


@dataclass
class BenchmarkResult:
    """Result of a single benchmark scenario execution."""
    scenario_name: str
    category: str
    tier: BuildTier
    arch: BuildArch
    platform_info: PlatformInfo
    metrics: List[BenchmarkMetric] = field(default_factory=list)
    timestamp: str = ""
    duration_seconds: float = 0.0
    success: bool = True
    error_message: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "category": self.category,
            "tier": self.tier.value,
            "arch": self.arch.value,
            "platform_info": self.platform_info.to_dict(),
            "metrics": [m.to_dict() for m in self.metrics],
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "success": self.success,
            "error_message": self.error_message,
        }


@dataclass
class BenchmarkScenario:
    """Definition of a benchmark scenario to execute."""
    name: str
    category: str
    description: str
    tier: BuildTier = BuildTier.STANDARD
    arch: BuildArch = BuildArch.CPU
    parameters: Dict[str, Any] = field(default_factory=dict)
    repeat: int = 3
    warmup: int = 1
    timeout_seconds: int = 600


# ---------------------------------------------------------------------------
# Platform detection helpers
# ---------------------------------------------------------------------------

def _run_cmd(cmd: List[str], timeout: int = 10) -> str:
    """Run a command and return stripped stdout, or empty string on failure."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return ""


def _detect_compiler() -> tuple:
    """Detect the C++ compiler family, version, and path.

    Returns:
        Tuple of (CompilerFamily, version_string, path_string).
    """
    system = platform.system()

    if system == "Windows":
        # Try MSVC via cl
        output = _run_cmd(["cl"])
        if not output:
            # cl prints to stderr
            try:
                result = subprocess.run(
                    ["cl"], capture_output=True, text=True, timeout=10
                )
                output = result.stderr.strip()
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                output = ""
        if "Microsoft" in output:
            version = ""
            for token in output.split():
                if token[0].isdigit():
                    version = token
                    break
            cl_path = shutil.which("cl") or "cl.exe"
            return CompilerFamily.MSVC, version, cl_path

    # Unix-like: check CXX env, then try g++, clang++
    cxx = os.environ.get("CXX", "")
    candidates = []
    if cxx:
        candidates.append(cxx)
    if system == "Darwin":
        candidates.extend(["clang++", "g++"])
    else:
        candidates.extend(["g++", "clang++"])

    for compiler in candidates:
        output = _run_cmd([compiler, "--version"])
        if not output:
            continue
        path = shutil.which(compiler) or compiler
        first_line = output.splitlines()[0].lower()
        if "clang" in first_line:
            version = ""
            for token in first_line.split():
                if token[0].isdigit():
                    version = token.rstrip(",")
                    break
            return CompilerFamily.CLANG, version, path
        if "g++" in first_line or "gcc" in first_line:
            version = ""
            for token in first_line.split():
                if token[0].isdigit():
                    version = token.rstrip(",")
                    break
            return CompilerFamily.GCC, version, path

    return CompilerFamily.UNKNOWN, "", ""


def _detect_cmake_version() -> str:
    output = _run_cmd(["cmake", "--version"])
    if output:
        first_line = output.splitlines()[0]
        parts = first_line.split()
        if parts:
            return parts[-1]
    return ""


def _detect_cpu_model() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Darwin":
        output = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if output:
            return output
    return platform.processor() or "unknown"


def _detect_cpu_cores() -> int:
    return os.cpu_count() or 1


def _detect_total_ram_mb() -> int:
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        kb = int(line.split()[1])
                        return kb // 1024
        except (OSError, ValueError):
            pass
    elif system == "Darwin":
        output = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if output:
            try:
                return int(output) // (1024 * 1024)
            except ValueError:
                pass
    return 0


def _detect_cuda() -> tuple:
    """Detect CUDA availability, version, and device name.

    Returns:
        Tuple of (available: bool, version: str | None, device: str | None).
    """
    nvcc = shutil.which("nvcc") or shutil.which("nvcc.exe")
    cuda_path = os.environ.get("CUDA_PATH", "")
    if not nvcc and cuda_path:
        candidate = os.path.join(cuda_path, "bin", "nvcc")
        if os.path.exists(candidate):
            nvcc = candidate

    if not nvcc:
        return False, None, None

    version = None
    output = _run_cmd([nvcc, "--version"])
    if output:
        for line in output.splitlines():
            if "release" in line.lower():
                parts = line.split("release")
                if len(parts) > 1:
                    version = parts[1].strip().split(",")[0].strip()
                break

    device = None
    smi_output = _run_cmd(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if smi_output:
        device = smi_output.splitlines()[0].strip()

    return True, version, device


def detect_platform() -> PlatformInfo:
    """Detect and return full platform information."""
    compiler_family, compiler_version, compiler_path = _detect_compiler()
    cuda_available, cuda_version, cuda_device = _detect_cuda()

    return PlatformInfo(
        os_name=platform.system(),
        os_version=platform.version(),
        architecture=platform.machine(),
        compiler_family=compiler_family,
        compiler_version=compiler_version,
        compiler_path=compiler_path,
        cmake_version=_detect_cmake_version(),
        python_version=platform.python_version(),
        cpu_model=_detect_cpu_model(),
        cpu_cores=_detect_cpu_cores(),
        total_ram_mb=_detect_total_ram_mb(),
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        cuda_device=cuda_device,
    )


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

# Default parameters for simulation benchmarks
DEFAULT_POINT_SIM_PARAMS = {
    "num_targets": [1, 10, 50, 100],
    "num_pulses": [64, 256],
    "samples_per_pulse": [256, 1024],
    "num_channels": 1,
}

DEFAULT_MESH_SIM_PARAMS = {
    "mesh_faces": [8, 100, 500],
    "density": [0.5, 1.0, 2.0],
    "level": ["frame", "pulse"],
}

DEFAULT_RCS_PARAMS = {
    "num_angles": [1, 36, 360],
    "density": [1.0, 2.0],
}

DEFAULT_LIDAR_PARAMS = {
    "num_phi": [10, 50],
    "num_theta": [10, 50],
}

DEFAULT_COMPILATION_PARAMS = {
    "cmake_build_type": "Release",
}


def generate_compilation_scenarios(
    tiers: Optional[List[BuildTier]] = None,
    archs: Optional[List[BuildArch]] = None,
) -> List[BenchmarkScenario]:
    """Generate compilation benchmark scenarios.

    Args:
        tiers: Build tiers to benchmark. Defaults to [FREE, STANDARD].
        archs: Build architectures. Defaults to [CPU].

    Returns:
        List of BenchmarkScenario for compilation benchmarks.
    """
    if tiers is None:
        tiers = [BuildTier.FREE, BuildTier.STANDARD]
    if archs is None:
        archs = [BuildArch.CPU]

    scenarios = []
    for tier in tiers:
        for arch in archs:
            scenarios.append(BenchmarkScenario(
                name=f"compilation_{tier.value}_{arch.value}",
                category="compilation",
                description=(
                    f"Full build pipeline: CMake configure + C++ compile + "
                    f"Cython build for tier={tier.value}, arch={arch.value}"
                ),
                tier=tier,
                arch=arch,
                parameters=DEFAULT_COMPILATION_PARAMS.copy(),
                repeat=1,
                warmup=0,
                timeout_seconds=1800,
            ))
    return scenarios


def generate_runtime_scenarios(
    tiers: Optional[List[BuildTier]] = None,
    archs: Optional[List[BuildArch]] = None,
) -> List[BenchmarkScenario]:
    """Generate runtime performance benchmark scenarios.

    Args:
        tiers: Build tiers. Defaults to [STANDARD].
        archs: Build architectures. Defaults to [CPU].

    Returns:
        List of BenchmarkScenario for runtime benchmarks.
    """
    if tiers is None:
        tiers = [BuildTier.STANDARD]
    if archs is None:
        archs = [BuildArch.CPU]

    scenarios = []
    for tier in tiers:
        for arch in archs:
            # Point simulation scenarios
            for num_targets in DEFAULT_POINT_SIM_PARAMS["num_targets"]:
                for num_pulses in DEFAULT_POINT_SIM_PARAMS["num_pulses"]:
                    scenarios.append(BenchmarkScenario(
                        name=f"point_sim_{tier.value}_{arch.value}_t{num_targets}_p{num_pulses}",
                        category="runtime_point_simulation",
                        description=(
                            f"PointSimulator with {num_targets} targets, "
                            f"{num_pulses} pulses ({tier.value}/{arch.value})"
                        ),
                        tier=tier,
                        arch=arch,
                        parameters={
                            "num_targets": num_targets,
                            "num_pulses": num_pulses,
                            "samples_per_pulse": 256,
                            "num_channels": 1,
                        },
                    ))

            # Mesh simulation scenarios
            for mesh_faces in DEFAULT_MESH_SIM_PARAMS["mesh_faces"]:
                for density in DEFAULT_MESH_SIM_PARAMS["density"]:
                    scenarios.append(BenchmarkScenario(
                        name=f"mesh_sim_{tier.value}_{arch.value}_f{mesh_faces}_d{density}",
                        category="runtime_mesh_simulation",
                        description=(
                            f"MeshSimulator with {mesh_faces} faces, "
                            f"density={density} ({tier.value}/{arch.value})"
                        ),
                        tier=tier,
                        arch=arch,
                        parameters={
                            "mesh_faces": mesh_faces,
                            "density": density,
                            "level": "frame",
                        },
                    ))

            # RCS scenarios
            for num_angles in DEFAULT_RCS_PARAMS["num_angles"]:
                scenarios.append(BenchmarkScenario(
                    name=f"rcs_sim_{tier.value}_{arch.value}_a{num_angles}",
                    category="runtime_rcs",
                    description=(
                        f"RcsSimulator with {num_angles} observation angles "
                        f"({tier.value}/{arch.value})"
                    ),
                    tier=tier,
                    arch=arch,
                    parameters={
                        "num_angles": num_angles,
                        "density": 1.0,
                    },
                ))

            # LiDAR scenarios
            for num_phi in DEFAULT_LIDAR_PARAMS["num_phi"]:
                for num_theta in DEFAULT_LIDAR_PARAMS["num_theta"]:
                    scenarios.append(BenchmarkScenario(
                        name=f"lidar_sim_{tier.value}_{arch.value}_p{num_phi}_t{num_theta}",
                        category="runtime_lidar",
                        description=(
                            f"LidarSimulator with phi={num_phi}, theta={num_theta} "
                            f"({tier.value}/{arch.value})"
                        ),
                        tier=tier,
                        arch=arch,
                        parameters={
                            "num_phi": num_phi,
                            "num_theta": num_theta,
                        },
                    ))

    return scenarios


def generate_memory_scenarios(
    tiers: Optional[List[BuildTier]] = None,
    archs: Optional[List[BuildArch]] = None,
) -> List[BenchmarkScenario]:
    """Generate memory usage benchmark scenarios.

    Args:
        tiers: Build tiers. Defaults to [STANDARD].
        archs: Build architectures. Defaults to [CPU].

    Returns:
        List of BenchmarkScenario for memory benchmarks.
    """
    if tiers is None:
        tiers = [BuildTier.STANDARD]
    if archs is None:
        archs = [BuildArch.CPU]

    scenarios = []
    for tier in tiers:
        for arch in archs:
            # Object construction memory
            scenarios.append(BenchmarkScenario(
                name=f"mem_object_construction_{tier.value}_{arch.value}",
                category="memory_object_construction",
                description=(
                    "Memory usage for Radar/Transmitter/Receiver shared_ptr "
                    f"construction ({tier.value}/{arch.value})"
                ),
                tier=tier,
                arch=arch,
                parameters={"num_channels": 4},
            ))

            # Target manager memory scaling
            for num_targets in [1, 10, 50]:
                scenarios.append(BenchmarkScenario(
                    name=f"mem_targets_{tier.value}_{arch.value}_t{num_targets}",
                    category="memory_target_management",
                    description=(
                        f"Memory for TargetsManager with {num_targets} targets "
                        f"({tier.value}/{arch.value})"
                    ),
                    tier=tier,
                    arch=arch,
                    parameters={"num_targets": num_targets},
                ))

            # Baseband buffer memory
            for samples in [256, 1024, 4096]:
                scenarios.append(BenchmarkScenario(
                    name=f"mem_baseband_{tier.value}_{arch.value}_s{samples}",
                    category="memory_baseband_buffer",
                    description=(
                        f"Memory for baseband buffers with {samples} samples "
                        f"({tier.value}/{arch.value})"
                    ),
                    tier=tier,
                    arch=arch,
                    parameters={"samples_per_pulse": samples, "num_pulses": 64},
                ))

    return scenarios


def generate_parallelization_scenarios(
    archs: Optional[List[BuildArch]] = None,
) -> List[BenchmarkScenario]:
    """Generate parallelization efficiency benchmark scenarios.

    Args:
        archs: Build architectures. Defaults to [CPU].

    Returns:
        List of BenchmarkScenario for parallelization benchmarks.
    """
    if archs is None:
        archs = [BuildArch.CPU]

    scenarios = []
    max_cores = os.cpu_count() or 4

    for arch in archs:
        if arch == BuildArch.CPU:
            # OpenMP thread scaling
            thread_counts = [1]
            t = 2
            while t <= max_cores:
                thread_counts.append(t)
                t *= 2
            if max_cores not in thread_counts:
                thread_counts.append(max_cores)

            for threads in thread_counts:
                scenarios.append(BenchmarkScenario(
                    name=f"omp_scaling_{threads}t",
                    category="parallelization_openmp",
                    description=(
                        f"OpenMP thread scaling with {threads} threads"
                    ),
                    tier=BuildTier.STANDARD,
                    arch=BuildArch.CPU,
                    parameters={
                        "num_threads": threads,
                        "num_targets": 50,
                        "num_pulses": 256,
                        "samples_per_pulse": 256,
                    },
                ))
        elif arch == BuildArch.GPU:
            # GPU vs CPU comparison
            scenarios.append(BenchmarkScenario(
                name="gpu_vs_cpu_point_sim",
                category="parallelization_gpu_vs_cpu",
                description="GPU vs CPU comparison for PointSimulator",
                tier=BuildTier.STANDARD,
                arch=BuildArch.GPU,
                parameters={
                    "num_targets": 100,
                    "num_pulses": 256,
                    "samples_per_pulse": 1024,
                },
            ))
            scenarios.append(BenchmarkScenario(
                name="gpu_vs_cpu_mesh_sim",
                category="parallelization_gpu_vs_cpu",
                description="GPU vs CPU comparison for MeshSimulator",
                tier=BuildTier.STANDARD,
                arch=BuildArch.GPU,
                parameters={
                    "mesh_faces": 500,
                    "density": 1.0,
                },
            ))

    return scenarios


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def save_results(
    results: List[BenchmarkResult],
    output_path: Path,
) -> None:
    """Save benchmark results to a JSON file.

    Args:
        results: List of BenchmarkResult to save.
        output_path: File path for the JSON output.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "benchmark_suite": "radarsimpy_cpp_performance",
        "version": __import__("benchmarks").__version__,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": [r.to_dict() for r in results],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_results(input_path: Path) -> List[Dict[str, Any]]:
    """Load benchmark results from a JSON file.

    Args:
        input_path: Path to the JSON results file.

    Returns:
        List of result dictionaries.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("results", [])


def print_results_summary(results: List[BenchmarkResult]) -> None:
    """Print a human-readable summary of benchmark results to stdout.

    Args:
        results: List of BenchmarkResult to summarize.
    """
    if not results:
        print("No benchmark results to display.")
        return

    # Group by category
    categories: Dict[str, List[BenchmarkResult]] = {}
    for r in results:
        categories.setdefault(r.category, []).append(r)

    print("\n" + "=" * 80)
    print("  RadarSimPy C++ Performance Benchmark Results")
    print("=" * 80)

    for category, cat_results in sorted(categories.items()):
        print(f"\n--- {category} ---")
        for r in cat_results:
            status = "PASS" if r.success else "FAIL"
            print(f"  [{status}] {r.scenario_name} ({r.duration_seconds:.2f}s)")
            if not r.success:
                print(f"         Error: {r.error_message}")
            for m in r.metrics:
                direction = "lower" if m.lower_is_better else "higher"
                print(f"         {m.name}: {m.value:.4f} {m.unit.value} ({direction} is better)")

    print("\n" + "=" * 80)
    total = len(results)
    passed = sum(1 for r in results if r.success)
    failed = total - passed
    print(f"  Total: {total}  |  Passed: {passed}  |  Failed: {failed}")
    print("=" * 80 + "\n")
