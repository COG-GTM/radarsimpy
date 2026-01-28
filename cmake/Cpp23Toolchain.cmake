# RadarSimPy C++23 Toolchain Configuration
# 
# This file configures the C++ compiler settings for C++23 standard compliance.
# Include this file in your CMake configuration or use it as a toolchain file.
#
# Usage:
#   cmake -DCMAKE_TOOLCHAIN_FILE=cmake/Cpp23Toolchain.cmake ..
#   OR
#   include(cmake/Cpp23Toolchain.cmake) in CMakeLists.txt

# Set C++23 standard
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for IDE support
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Platform-specific compiler flags for C++23 support
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC-specific flags for C++23
    # GCC 11+ required for basic C++23 support
    # GCC 12+ recommended for std::expected
    # GCC 13+ recommended for std::mdspan
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "11.0")
        message(FATAL_ERROR "GCC 11 or later is required for C++23 support. Found: ${CMAKE_CXX_COMPILER_VERSION}")
    endif()
    
    # Enable additional warnings and optimizations
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
    )
    
    # Enable C++23 features that may need explicit flags
    # Note: Most C++23 features are enabled by -std=c++23 automatically
    
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    # Clang-specific flags for C++23
    # Clang 15+ required for C++23 support
    # Apple Clang 15+ (Xcode 15+) required for C++23 support
    if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "15.0")
            message(FATAL_ERROR "Apple Clang 15 or later is required for C++23 support. Found: ${CMAKE_CXX_COMPILER_VERSION}")
        endif()
    else()
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "15.0")
            message(FATAL_ERROR "Clang 15 or later is required for C++23 support. Found: ${CMAKE_CXX_COMPILER_VERSION}")
        endif()
    endif()
    
    # Enable additional warnings
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
    )
    
    # Use libc++ for better C++23 support on Clang
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        # Only set for non-Apple Clang; Apple Clang uses libc++ by default
        option(USE_LIBCXX "Use libc++ instead of libstdc++" OFF)
        if(USE_LIBCXX)
            add_compile_options(-stdlib=libc++)
            add_link_options(-stdlib=libc++)
        endif()
    endif()
    
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # MSVC-specific flags for C++23
    # MSVC 19.36+ (Visual Studio 2022 17.6+) required for C++23 support
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "19.36")
        message(FATAL_ERROR "MSVC 19.36 (Visual Studio 2022 17.6) or later is required for C++23 support. Found: ${CMAKE_CXX_COMPILER_VERSION}")
    endif()
    
    # Enable C++23 standard
    add_compile_options(/std:c++latest)
    
    # Enable additional warnings
    add_compile_options(
        /W4
        /permissive-
    )
    
    # Enable conformance mode
    add_compile_options(/Zc:__cplusplus)
    
else()
    message(WARNING "Unknown compiler: ${CMAKE_CXX_COMPILER_ID}. C++23 support may not be fully available.")
endif()

# Feature detection for C++23 features
include(CheckCXXSourceCompiles)

# Check for std::expected support
check_cxx_source_compiles("
    #include <expected>
    int main() {
        std::expected<int, std::string> e = 42;
        return e.value();
    }
" HAS_STD_EXPECTED)

if(HAS_STD_EXPECTED)
    message(STATUS "C++23 std::expected is available")
    add_compile_definitions(RADARSIMPY_HAS_EXPECTED=1)
else()
    message(STATUS "C++23 std::expected is NOT available - using fallback")
    add_compile_definitions(RADARSIMPY_HAS_EXPECTED=0)
endif()

# Check for std::mdspan support
check_cxx_source_compiles("
    #include <mdspan>
    int main() {
        int data[12] = {};
        std::mdspan<int, std::extents<size_t, 3, 4>> m(data);
        return m[0, 0];
    }
" HAS_STD_MDSPAN)

if(HAS_STD_MDSPAN)
    message(STATUS "C++23 std::mdspan is available")
    add_compile_definitions(RADARSIMPY_HAS_MDSPAN=1)
else()
    message(STATUS "C++23 std::mdspan is NOT available - using fallback")
    add_compile_definitions(RADARSIMPY_HAS_MDSPAN=0)
endif()

# Check for C++20 ranges support (used extensively in C++23 code)
check_cxx_source_compiles("
    #include <ranges>
    #include <vector>
    int main() {
        std::vector<int> v = {1, 2, 3, 4, 5};
        auto even = v | std::views::filter([](int i) { return i % 2 == 0; });
        return 0;
    }
" HAS_STD_RANGES)

if(HAS_STD_RANGES)
    message(STATUS "C++20 std::ranges is available")
    add_compile_definitions(RADARSIMPY_HAS_RANGES=1)
else()
    message(STATUS "C++20 std::ranges is NOT available")
    add_compile_definitions(RADARSIMPY_HAS_RANGES=0)
endif()

# Print configuration summary
message(STATUS "")
message(STATUS "RadarSimPy C++23 Configuration Summary:")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  std::expected: ${HAS_STD_EXPECTED}")
message(STATUS "  std::mdspan: ${HAS_STD_MDSPAN}")
message(STATUS "  std::ranges: ${HAS_STD_RANGES}")
message(STATUS "")
