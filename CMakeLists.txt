cmake_minimum_required(VERSION 3.16)
project(ProtoA VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Put all executables and DLLs in a unified bin directory per configuration
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

include(FetchContent)

# yaml-cpp
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    yaml-cpp
    GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
    GIT_TAG 0.8.0
)
FetchContent_MakeAvailable(yaml-cpp)

# GoogleTest
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
)
FetchContent_MakeAvailable(googletest)

# stb (header-only image I/O: stb_image.h, stb_image_write.h)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master
)
FetchContent_MakeAvailable(stb)
add_library(stb_headers INTERFACE)
target_include_directories(stb_headers INTERFACE "${stb_SOURCE_DIR}")

# Interface library for Layer 0 C-ABI header
add_library(core_sdk_abi INTERFACE)
target_include_directories(core_sdk_abi INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Bootstrap core library (shared between CoreBootstrap.exe and tests)
add_library(core_bootstrap_lib STATIC
    bootstrap/core_bootstrap.cpp
    bootstrap/pipeline_bus.cpp
)
target_include_directories(core_bootstrap_lib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/bootstrap"
)
target_link_libraries(core_bootstrap_lib PUBLIC
    core_sdk_abi
    yaml-cpp::yaml-cpp
)
if(UNIX AND NOT APPLE)
    target_link_libraries(core_bootstrap_lib PUBLIC dl pthread)
endif()

# CoreBootstrap executable
add_executable(CoreBootstrap
    bootstrap/main.cpp
)
target_link_libraries(CoreBootstrap PRIVATE core_bootstrap_lib)

# Module DLLs (export only core_create_module)
function(add_core_module target_name source_file)
    add_library(${target_name} SHARED ${source_file})
    target_compile_definitions(${target_name} PRIVATE CORE_SDK_BUILD_MODULE)
    target_link_libraries(${target_name} PRIVATE core_sdk_abi yaml-cpp::yaml-cpp)
    set_target_properties(${target_name} PROPERTIES PREFIX "")
endfunction()

add_core_module(dummy_source modules/dummy_source/dummy_source.cpp)
add_core_module(dummy_sink modules/dummy_sink/dummy_sink.cpp)
add_core_module(bad_abi_dummy modules/bad_abi_dummy/bad_abi_dummy.cpp)

# Phase 2-1 Image Pipeline Modules
add_core_module(image_replay modules/image_replay/image_replay.cpp)
target_link_libraries(image_replay PRIVATE stb_headers)

add_core_module(simple_inspector modules/simple_inspector/simple_inspector.cpp)
add_core_module(simple_inspector_v2 modules/simple_inspector_v2/simple_inspector_v2.cpp)

add_core_module(result_saver modules/result_saver/result_saver.cpp)
target_link_libraries(result_saver PRIVATE stb_headers)

# Phase 2-2 Python Proxy Adapter DLL
add_core_module(python_proxy modules/python_proxy/python_proxy.cpp)
if(WIN32)
    target_link_libraries(python_proxy PRIVATE ws2_32)
endif()

# Phase 3 C++ Visualizer DLL
add_core_module(cpp_visualizer modules/cpp_visualizer/cpp_visualizer.cpp)

# Phase 2 GPU Optimization: Optional C++ TensorRT Inferencer DLL
set(TENSORRT_ROOT "" CACHE PATH "Path to TensorRT SDK root (containing include/ and lib/)")
if(NOT TENSORRT_ROOT AND DEFINED ENV{TENSORRT_ROOT})
    set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}")
endif()
if(NOT TENSORRT_ROOT)
    file(GLOB _trt_candidates
        "C:/Users/$ENV{USERNAME}/TensorRT/TensorRT-10.8*"
        "C:/Users/$ENV{USERNAME}/TensorRT/TensorRT-*"
        "C:/TensorRT*"
        "C:/Program Files/TensorRT*"
    )
    if(_trt_candidates)
        list(GET _trt_candidates 0 TENSORRT_ROOT)
    endif()
endif()

find_package(CUDAToolkit QUIET)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS "${TENSORRT_ROOT}/include" NO_DEFAULT_PATH)
find_library(TENSORRT_NVINFER_LIB NAMES nvinfer_10 nvinfer HINTS "${TENSORRT_ROOT}/lib" NO_DEFAULT_PATH)
find_library(TENSORRT_ONNXPARSER_LIB NAMES nvonnxparser_10 nvonnxparser HINTS "${TENSORRT_ROOT}/lib" NO_DEFAULT_PATH)

set(PROTOA_HAS_TRT OFF)
if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND TENSORRT_NVINFER_LIB AND TENSORRT_ONNXPARSER_LIB)
    set(PROTOA_HAS_TRT ON)
    message(STATUS "TensorRT SDK found at ${TENSORRT_ROOT} (CUDA ${CUDAToolkit_VERSION}) - building cpp_trt_inferencer")
    add_core_module(cpp_trt_inferencer modules/cpp_trt_inferencer/cpp_trt_inferencer.cpp)
    target_include_directories(cpp_trt_inferencer PRIVATE "${TENSORRT_INCLUDE_DIR}")
    target_link_libraries(cpp_trt_inferencer PRIVATE
        CUDA::cudart
        "${TENSORRT_NVINFER_LIB}"
        "${TENSORRT_ONNXPARSER_LIB}"
    )
    if(WIN32)
        file(GLOB _trt_runtime_dlls
            "${TENSORRT_ROOT}/lib/nvinfer_10.dll"
            "${TENSORRT_ROOT}/lib/nvonnxparser_10.dll"
            "${TENSORRT_ROOT}/lib/nvinfer_builder_resource_10.dll"
            "${TENSORRT_ROOT}/lib/nvinfer_plugin_10.dll"
        )
        foreach(_dll ${_trt_runtime_dlls})
            add_custom_command(TARGET cpp_trt_inferencer POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/libs/$<CONFIG>"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "${CMAKE_BINARY_DIR}/libs/$<CONFIG>"
            )
        endforeach()
    endif()
else()
    message(STATUS "TensorRT SDK or CUDA Toolkit not found - skipping cpp_trt_inferencer (existing targets unaffected)")
endif()

# Sample image generator utility
add_executable(generate_samples data/generate_samples.cpp)
target_link_libraries(generate_samples PRIVATE stb_headers)

# Tests
enable_testing()

add_executable(contract_test
    tests/contract_test.cpp
)
target_link_libraries(contract_test PRIVATE
    core_bootstrap_lib
    GTest::gtest_main
)
target_compile_definitions(contract_test PRIVATE
    PROTOA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    $<$<BOOL:${PROTOA_HAS_TRT}>:PROTOA_HAS_TRT=1>
)

include(GoogleTest)
gtest_discover_tests(contract_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
