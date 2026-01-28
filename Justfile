# RadarSimPy Unified Build Script
# A cross-platform task runner using Just (https://github.com/casey/just)
#
# Installation:
#   - Windows: winget install Casey.Just
#   - macOS: brew install just
#   - Linux: cargo install just OR snap install --edge --classic just
#
# Usage:
#   just                    # Show available recipes
#   just build              # Default CPU build with standard tier
#   just build-gpu          # GPU build with standard tier
#   just build-free         # Free tier CPU build
#   just test               # Run all tests
#   just clean              # Clean build artifacts
#   just docker-build       # Build using Docker

# Default recipe shows help
default:
    @just --list

# Set shell based on OS
set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]
set shell := ["bash", "-cu"]

# Configuration variables
tier := "standard"
arch := "cpu"
jobs := "0"
verbose := "false"

# Detect platform
os := os()
arch_name := arch()

# =============================================================================
# Main Build Recipes
# =============================================================================

# Build RadarSimPy with default settings (standard tier, CPU)
build: _check-deps
    @echo "Building RadarSimPy (tier={{tier}}, arch={{arch}})..."
    @just _build-cpp
    @just _build-python
    @just _install-libs
    @echo "Build completed successfully!"

# Build with GPU support (requires CUDA)
build-gpu:
    @just tier=standard arch=gpu build

# Build free tier (limited features)
build-free:
    @just tier=free arch=cpu build

# Build free tier with GPU
build-free-gpu:
    @just tier=free arch=gpu build

# Debug build
build-debug: _check-deps
    @echo "Building RadarSimPy in debug mode..."
    @just _build-cpp-debug
    @just _build-python
    @just _install-libs
    @echo "Debug build completed!"

# =============================================================================
# CMake Preset Builds
# =============================================================================

# Build using CMake presets (recommended)
[linux]
preset-build preset:
    @echo "Building with CMake preset: {{preset}}"
    cmake --preset {{preset}} -S src/radarsimcpp
    cmake --build --preset {{preset}}

[macos]
preset-build preset:
    @echo "Building with CMake preset: {{preset}}"
    cmake --preset {{preset}} -S src/radarsimcpp
    cmake --build --preset {{preset}}

[windows]
preset-build preset:
    @echo "Building with CMake preset: {{preset}}"
    cmake --preset {{preset}} -S src/radarsimcpp
    cmake --build --preset {{preset}}

# List available CMake presets
list-presets:
    @cmake --list-presets -S src/radarsimcpp 2>/dev/null || echo "CMake presets require CMake 3.21+"

# =============================================================================
# Testing Recipes
# =============================================================================

# Run all tests (C++ and Python)
test: _test-cpp _test-python
    @echo "All tests completed!"

# Run C++ unit tests only
test-cpp: _test-cpp

# Run Python unit tests only
test-python: _test-python

# Run tests with verbose output
test-verbose:
    @just verbose=true test

# =============================================================================
# Docker Recipes
# =============================================================================

# Build Docker image for Ubuntu 22.04
docker-build-ubuntu22:
    docker build -t radarsimpy:ubuntu22.04 -f docker/Dockerfile.ubuntu22 .

# Build Docker image for Ubuntu 24.04
docker-build-ubuntu24:
    docker build -t radarsimpy:ubuntu24.04 -f docker/Dockerfile.ubuntu24 .

# Build using Docker (Ubuntu 22.04)
docker-build: docker-build-ubuntu22
    docker run --rm -v "$(pwd):/workspace" radarsimpy:ubuntu22.04 just build

# Build GPU version using Docker (requires nvidia-docker)
docker-build-gpu:
    docker build -t radarsimpy:ubuntu22.04-cuda -f docker/Dockerfile.ubuntu22-cuda .
    docker run --rm --gpus all -v "$(pwd):/workspace" radarsimpy:ubuntu22.04-cuda just build-gpu

# Run tests in Docker
docker-test:
    docker run --rm -v "$(pwd):/workspace" radarsimpy:ubuntu22.04 just test

# Interactive Docker shell
docker-shell:
    docker run -it --rm -v "$(pwd):/workspace" radarsimpy:ubuntu22.04 bash

# =============================================================================
# Cleaning Recipes
# =============================================================================

# Clean all build artifacts
clean:
    @echo "Cleaning build artifacts..."
    rm -rf build/
    rm -rf src/radarsimcpp/build/
    rm -rf radarsimpy/
    rm -rf *.egg-info/
    rm -rf dist/
    rm -rf .pytest_cache/
    find . -name "*.pyc" -delete 2>/dev/null || true
    find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
    find ./src/radarsimpy -name "*.c" -delete 2>/dev/null || true
    find ./src/radarsimpy -name "*.cpp" -delete 2>/dev/null || true
    find ./src/radarsimpy -name "*.html" -delete 2>/dev/null || true
    @echo "Clean completed!"

# Clean only C++ build artifacts
clean-cpp:
    rm -rf src/radarsimcpp/build/
    rm -rf build/

# Clean only Python build artifacts
clean-python:
    rm -rf *.egg-info/
    rm -rf dist/
    rm -rf .pytest_cache/
    find . -name "*.pyc" -delete 2>/dev/null || true
    find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# =============================================================================
# Documentation Recipes
# =============================================================================

# Build HTML documentation
docs:
    cd gen_docs && make html

# Build and open documentation
docs-open: docs
    @if [ "{{os}}" = "macos" ]; then open gen_docs/_build/html/index.html; \
    elif [ "{{os}}" = "linux" ]; then xdg-open gen_docs/_build/html/index.html 2>/dev/null || echo "Open gen_docs/_build/html/index.html in your browser"; \
    else start gen_docs/_build/html/index.html; fi

# Clean documentation build
docs-clean:
    cd gen_docs && make clean

# =============================================================================
# Development Recipes
# =============================================================================

# Install development dependencies
setup-dev:
    pip install -r requirements-dev.txt

# Validate build environment
check-env:
    python build_config.py

# Format Python code
format:
    black src/radarsimpy tests
    isort src/radarsimpy tests

# Lint Python code
lint:
    pylint src/radarsimpy
    mypy src/radarsimpy

# =============================================================================
# Internal Recipes (prefixed with _)
# =============================================================================

# Check dependencies
[private]
_check-deps:
    @command -v cmake >/dev/null 2>&1 || { echo "Error: CMake is required but not installed."; exit 1; }
    @command -v python3 >/dev/null 2>&1 || { echo "Error: Python 3 is required but not installed."; exit 1; }
    @python3 -c "import cython" 2>/dev/null || { echo "Error: Cython is required. Install with: pip install cython"; exit 1; }

# Build C++ library
[private]
[linux]
_build-cpp:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building C++ library..."
    mkdir -p src/radarsimcpp/build
    cd src/radarsimcpp/build
    
    # Determine compiler based on Ubuntu version
    if command -v gcc-13 &> /dev/null; then
        CC=gcc-13 CXX=g++-13 cmake .. -DCMAKE_BUILD_TYPE=Release \
            -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}} \
            $([ "{{arch}}" = "gpu" ] && echo "-DUSE_CUDA=ON" || echo "-DUSE_CUDA=OFF")
    else
        CC=gcc-11 CXX=g++-11 cmake .. -DCMAKE_BUILD_TYPE=Release \
            -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}} \
            $([ "{{arch}}" = "gpu" ] && echo "-DUSE_CUDA=ON" || echo "-DUSE_CUDA=OFF")
    fi
    
    cmake --build . --parallel {{jobs}}

[private]
[macos]
_build-cpp:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building C++ library..."
    mkdir -p src/radarsimcpp/build
    cd src/radarsimcpp/build
    
    # Use GCC on Intel, Clang on ARM
    if [ "{{arch_name}}" = "aarch64" ] || [ "{{arch_name}}" = "arm64" ]; then
        cmake .. -DCMAKE_BUILD_TYPE=Release \
            -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}} \
            -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
    else
        cmake .. -DCMAKE_BUILD_TYPE=Release \
            -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}} \
            -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
    fi
    
    cmake --build . --parallel {{jobs}}

[private]
[windows]
_build-cpp:
    @echo "Building C++ library..."
    if (!(Test-Path "src/radarsimcpp/build")) { New-Item -ItemType Directory -Path "src/radarsimcpp/build" }
    Push-Location src/radarsimcpp/build
    $cudaFlag = if ("{{arch}}" -eq "gpu") { "-DUSE_CUDA=ON" } else { "-DUSE_CUDA=OFF" }
    cmake .. -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}} $cudaFlag
    cmake --build . --config Release --parallel {{jobs}}
    Pop-Location

# Build C++ library in debug mode
[private]
[linux]
_build-cpp-debug:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building C++ library (debug)..."
    mkdir -p src/radarsimcpp/build
    cd src/radarsimcpp/build
    cmake .. -DCMAKE_BUILD_TYPE=Debug -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}}
    cmake --build . --parallel {{jobs}}

[private]
[macos]
_build-cpp-debug:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building C++ library (debug)..."
    mkdir -p src/radarsimcpp/build
    cd src/radarsimcpp/build
    cmake .. -DCMAKE_BUILD_TYPE=Debug -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}}
    cmake --build . --parallel {{jobs}}

[private]
[windows]
_build-cpp-debug:
    @echo "Building C++ library (debug)..."
    if (!(Test-Path "src/radarsimcpp/build")) { New-Item -ItemType Directory -Path "src/radarsimcpp/build" }
    Push-Location src/radarsimcpp/build
    cmake .. -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Debug -DRADARSIMPY_TIER={{tier}} -DRADARSIMPY_ARCH={{arch}}
    cmake --build . --config Debug --parallel {{jobs}}
    Pop-Location

# Build Python extensions
[private]
_build-python:
    @echo "Building Python extensions with Cython..."
    python3 setup.py build_ext -b ./ --tier {{tier}} --arch {{arch}}

# Install libraries to output directory
[private]
[linux]
_install-libs:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Installing library files..."
    mkdir -p radarsimpy/lib
    cp src/radarsimpy/*.py radarsimpy/ 2>/dev/null || true
    cp src/radarsimpy/lib/__init__.py radarsimpy/lib/ 2>/dev/null || true
    find src/radarsimcpp/build -name "*.so" -exec cp {} radarsimpy/ \; 2>/dev/null || true

[private]
[macos]
_install-libs:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Installing library files..."
    mkdir -p radarsimpy/lib
    cp src/radarsimpy/*.py radarsimpy/ 2>/dev/null || true
    cp src/radarsimpy/lib/__init__.py radarsimpy/lib/ 2>/dev/null || true
    find src/radarsimcpp/build -name "*.dylib" -exec cp {} radarsimpy/ \; 2>/dev/null || true
    find src/radarsimcpp/build -name "*.so" -exec cp {} radarsimpy/ \; 2>/dev/null || true

[private]
[windows]
_install-libs:
    @echo "Installing library files..."
    if (!(Test-Path "radarsimpy/lib")) { New-Item -ItemType Directory -Path "radarsimpy/lib" -Force }
    Copy-Item src/radarsimpy/*.py radarsimpy/ -ErrorAction SilentlyContinue
    Copy-Item src/radarsimpy/lib/__init__.py radarsimpy/lib/ -ErrorAction SilentlyContinue
    Get-ChildItem -Path src/radarsimcpp/build -Recurse -Filter "*.dll" | Copy-Item -Destination radarsimpy/ -ErrorAction SilentlyContinue
    Get-ChildItem -Path src/radarsimcpp/build -Recurse -Filter "*.pyd" | Copy-Item -Destination radarsimpy/ -ErrorAction SilentlyContinue

# Run C++ tests
[private]
_test-cpp:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Running C++ unit tests..."
    if [ -f "src/radarsimcpp/build/radarsimcpp_test" ]; then
        cd src/radarsimcpp/build
        ctest --output-on-failure --parallel {{jobs}}
    else
        echo "Warning: C++ test executable not found. Skipping C++ tests."
    fi

# Run Python tests
[private]
_test-python:
    @echo "Running Python unit tests..."
    pytest tests/ -v $([ "{{verbose}}" = "true" ] && echo "-s" || echo "")
