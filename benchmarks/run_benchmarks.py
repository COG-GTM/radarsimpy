#!/usr/bin/env python3
"""
RadarSimPy C++ Performance Benchmark Runner

Main entry point for executing the comprehensive performance benchmark suite
for the radarsimcpp C++ backend. Supports selective execution of benchmark
categories and configurable output formats.

Usage:
    # Run all benchmarks
    python -m benchmarks.run_benchmarks

    # Run specific categories
    python -m benchmarks.run_benchmarks --category compilation
    python -m benchmarks.run_benchmarks --category runtime
    python -m benchmarks.run_benchmarks --category memory
    python -m benchmarks.run_benchmarks --category parallelization

    # Specify build configuration
    python -m benchmarks.run_benchmarks --tier standard --arch cpu

    # Custom output
    python -m benchmarks.run_benchmarks --output results/benchmark_results.json

    # List available scenarios without running
    python -m benchmarks.run_benchmarks --list
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

from benchmarks.benchmark_config import (
    BenchmarkResult,
    BenchmarkScenario,
    BuildArch,
    BuildTier,
    PlatformInfo,
    detect_platform,
    generate_compilation_scenarios,
    generate_memory_scenarios,
    generate_parallelization_scenarios,
    generate_runtime_scenarios,
    print_results_summary,
    save_results,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the benchmark runner.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="RadarSimPy C++ Performance Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Categories:
  compilation       CMake configure and C++ compilation time
  runtime           Simulation engine execution performance
  memory            Memory usage and allocation patterns
  parallelization   OpenMP scaling and GPU vs CPU comparison
  all               Run all benchmark categories (default)

Examples:
  %(prog)s                                    Run all benchmarks
  %(prog)s --category runtime --tier standard Run runtime benchmarks (standard tier)
  %(prog)s --category compilation --list      List compilation scenarios
  %(prog)s --output my_results.json           Save results to custom path
        """,
    )

    parser.add_argument(
        "--category",
        choices=["all", "compilation", "runtime", "memory", "parallelization"],
        default="all",
        help="Benchmark category to run (default: all)",
    )
    parser.add_argument(
        "--tier",
        choices=["free", "standard", "both"],
        default="standard",
        help="Build tier to benchmark (default: standard)",
    )
    parser.add_argument(
        "--arch",
        choices=["cpu", "gpu", "both"],
        default="cpu",
        help="Build architecture to benchmark (default: cpu)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: benchmark_results/results_<timestamp>.json)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available benchmark scenarios without running them",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="Override the number of repetitions for each benchmark",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Override the number of warmup runs for each benchmark",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output during benchmarking",
    )

    return parser.parse_args()


def resolve_tiers(tier_arg: str) -> List[BuildTier]:
    """Convert tier argument string to list of BuildTier enums.

    Args:
        tier_arg: Tier argument from CLI ("free", "standard", or "both").

    Returns:
        List of BuildTier values.
    """
    if tier_arg == "both":
        return [BuildTier.FREE, BuildTier.STANDARD]
    return [BuildTier(tier_arg)]


def resolve_archs(arch_arg: str, platform_info: PlatformInfo) -> List[BuildArch]:
    """Convert arch argument string to list of BuildArch enums.

    Filters out GPU if CUDA is not available on the platform.

    Args:
        arch_arg: Architecture argument from CLI ("cpu", "gpu", or "both").
        platform_info: Detected platform information.

    Returns:
        List of BuildArch values.
    """
    if arch_arg == "both":
        archs = [BuildArch.CPU]
        if platform_info.cuda_available:
            archs.append(BuildArch.GPU)
        else:
            print("  Note: GPU architecture skipped (CUDA not available)")
        return archs
    if arch_arg == "gpu" and not platform_info.cuda_available:
        print("  Warning: GPU requested but CUDA not available. Falling back to CPU.")
        return [BuildArch.CPU]
    return [BuildArch(arch_arg)]


def collect_scenarios(
    category: str,
    tiers: List[BuildTier],
    archs: List[BuildArch],
) -> List[BenchmarkScenario]:
    """Collect all scenarios for the given category and configuration.

    Args:
        category: Benchmark category name or "all".
        tiers: Build tiers to include.
        archs: Build architectures to include.

    Returns:
        List of BenchmarkScenario to execute.
    """
    scenarios: List[BenchmarkScenario] = []

    if category in ("all", "compilation"):
        scenarios.extend(generate_compilation_scenarios(tiers=tiers, archs=archs))

    if category in ("all", "runtime"):
        scenarios.extend(generate_runtime_scenarios(tiers=tiers, archs=archs))

    if category in ("all", "memory"):
        scenarios.extend(generate_memory_scenarios(tiers=tiers, archs=archs))

    if category in ("all", "parallelization"):
        scenarios.extend(generate_parallelization_scenarios(archs=archs))

    return scenarios


def list_scenarios(scenarios: List[BenchmarkScenario]) -> None:
    """Print a formatted list of benchmark scenarios.

    Args:
        scenarios: Scenarios to list.
    """
    if not scenarios:
        print("No scenarios found for the given configuration.")
        return

    # Group by category
    categories = {}
    for s in scenarios:
        categories.setdefault(s.category, []).append(s)

    print("\n" + "=" * 70)
    print("  Available Benchmark Scenarios")
    print("=" * 70)

    for cat, cat_scenarios in sorted(categories.items()):
        print(f"\n  [{cat}] ({len(cat_scenarios)} scenarios)")
        for s in cat_scenarios:
            print(f"    - {s.name}")
            print(f"      {s.description}")
            print(f"      tier={s.tier.value} arch={s.arch.value} repeat={s.repeat}")

    print(f"\nTotal: {len(scenarios)} scenarios")
    print("=" * 70 + "\n")


def apply_overrides(
    scenarios: List[BenchmarkScenario],
    repeat: Optional[int],
    warmup: Optional[int],
) -> None:
    """Apply CLI overrides to scenario parameters.

    Args:
        scenarios: Scenarios to modify in-place.
        repeat: Override repeat count, or None to keep defaults.
        warmup: Override warmup count, or None to keep defaults.
    """
    for s in scenarios:
        if repeat is not None:
            s.repeat = repeat
        if warmup is not None:
            s.warmup = warmup


def run_all(
    category: str,
    scenarios: List[BenchmarkScenario],
    platform_info: PlatformInfo,
) -> List[BenchmarkResult]:
    """Execute benchmarks for the specified category.

    Dispatches to the appropriate benchmark runner module based on category.

    Args:
        category: Benchmark category or "all".
        scenarios: Pre-collected scenarios.
        platform_info: Platform information.

    Returns:
        Combined list of BenchmarkResult.
    """
    results: List[BenchmarkResult] = []

    # Split scenarios by category for dispatching
    compilation_scenarios = [s for s in scenarios if s.category == "compilation"]
    runtime_scenarios = [s for s in scenarios if s.category.startswith("runtime_")]
    memory_scenarios = [s for s in scenarios if s.category.startswith("memory_")]
    parallel_scenarios = [s for s in scenarios if s.category.startswith("parallelization_")]

    if compilation_scenarios:
        print("\n--- Compilation Benchmarks ---")
        from benchmarks.benchmark_compilation import run_compilation_benchmarks
        results.extend(run_compilation_benchmarks(
            scenarios=compilation_scenarios,
            platform_info=platform_info,
        ))

    if runtime_scenarios:
        print("\n--- Runtime Performance Benchmarks ---")
        from benchmarks.benchmark_runtime import run_runtime_benchmarks
        results.extend(run_runtime_benchmarks(
            scenarios=runtime_scenarios,
            platform_info=platform_info,
        ))

    if memory_scenarios:
        print("\n--- Memory Usage Benchmarks ---")
        from benchmarks.benchmark_memory import run_memory_benchmarks
        results.extend(run_memory_benchmarks(
            scenarios=memory_scenarios,
            platform_info=platform_info,
        ))

    if parallel_scenarios:
        print("\n--- Parallelization Efficiency Benchmarks ---")
        from benchmarks.benchmark_parallelization import run_parallelization_benchmarks
        results.extend(run_parallelization_benchmarks(
            scenarios=parallel_scenarios,
            platform_info=platform_info,
        ))

    return results


def main() -> int:
    """Main entry point for the benchmark runner.

    Returns:
        Exit code (0 for success, 1 for failures).
    """
    args = parse_args()

    print("=" * 70)
    print("  RadarSimPy C++ Performance Benchmark Suite")
    print("=" * 70)

    # Detect platform
    print("\nDetecting platform...")
    platform_info = detect_platform()
    print(f"  OS:       {platform_info.os_name} ({platform_info.os_version[:50]})")
    print(f"  Arch:     {platform_info.architecture}")
    print(f"  Compiler: {platform_info.compiler_family.value} {platform_info.compiler_version}")
    print(f"  CMake:    {platform_info.cmake_version}")
    print(f"  Python:   {platform_info.python_version}")
    print(f"  CPU:      {platform_info.cpu_model} ({platform_info.cpu_cores} cores)")
    print(f"  RAM:      {platform_info.total_ram_mb} MB")
    print(f"  CUDA:     {'Yes (' + (platform_info.cuda_version or 'unknown') + ')' if platform_info.cuda_available else 'No'}")

    # Resolve configuration
    tiers = resolve_tiers(args.tier)
    archs = resolve_archs(args.arch, platform_info)

    print(f"\nConfiguration:")
    print(f"  Category: {args.category}")
    print(f"  Tiers:    {', '.join(t.value for t in tiers)}")
    print(f"  Archs:    {', '.join(a.value for a in archs)}")

    # Collect scenarios
    scenarios = collect_scenarios(args.category, tiers, archs)
    apply_overrides(scenarios, args.repeat, args.warmup)

    if args.list:
        list_scenarios(scenarios)
        return 0

    if not scenarios:
        print("\nNo benchmark scenarios to run. Check your --category, --tier, and --arch settings.")
        return 1

    print(f"\nRunning {len(scenarios)} benchmark scenarios...")

    # Execute benchmarks
    start_time = time.perf_counter()
    results = run_all(args.category, scenarios, platform_info)
    total_time = time.perf_counter() - start_time

    # Print summary
    print_results_summary(results)
    print(f"Total benchmark suite time: {total_time:.1f}s")

    # Save results
    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path("benchmark_results")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"results_{timestamp}.json"

    save_results(results, output_path)
    print(f"Results saved to: {output_path}")

    # Return exit code based on success
    failed = sum(1 for r in results if not r.success)
    if failed > 0:
        print(f"\nWarning: {failed} benchmark(s) failed.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
