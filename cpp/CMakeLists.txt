cmake_minimum_required(VERSION 3.20)
project(kvopt_bridge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(KVVAULT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../kvvault" CACHE PATH
    "Path to existing KVVault C++20 repository")

option(KVOPT_BUILD_TESTS "Build C++ unit test and microbenchmark binary" ON)

find_package(Threads REQUIRED)

set(KVVAULT_CORE_SRCS
    "${KVVAULT_ROOT}/src/codec.cpp"
    "${KVVAULT_ROOT}/src/nvme_slab.cpp"
    "${KVVAULT_ROOT}/src/prefix_index.cpp"
    "${KVVAULT_ROOT}/src/engine.cpp"
)

foreach(_src ${KVVAULT_CORE_SRCS})
    if(NOT EXISTS "${_src}")
        message(FATAL_ERROR "Missing KVVault source file: ${_src} (check KVVAULT_ROOT)")
    endif()
endforeach()

add_library(kvopt_bridge_objects OBJECT
    ${KVVAULT_CORE_SRCS}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kvopt_kernels.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/kvopt_ffi.cpp"
)

target_include_directories(kvopt_bridge_objects
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${KVVAULT_ROOT}/include"
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(kvopt_bridge_objects PRIVATE
        -Wall
        -Wextra
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O2 -g>
        $<$<CONFIG:Debug>:-O0 -g>
    )
endif()

add_library(kvopt_bridge STATIC)
add_library(kvopt_bridge_shared SHARED)
set_target_properties(kvopt_bridge_shared PROPERTIES
    OUTPUT_NAME kvopt_bridge
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
)
foreach(target IN ITEMS kvopt_bridge kvopt_bridge_shared)
    target_link_libraries(${target} PUBLIC kvopt_bridge_objects Threads::Threads)
endforeach()

if(KVOPT_BUILD_TESTS)
    enable_testing()
    add_executable(test_cpp_kernels
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cpp_kernels.cpp"
    )
    target_link_libraries(test_cpp_kernels PRIVATE kvopt_bridge)
    target_compile_options(test_cpp_kernels PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3>)
    add_test(NAME test_cpp_kernels COMMAND test_cpp_kernels)
endif()
