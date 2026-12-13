cmake_minimum_required(VERSION 3.16)
project(intelhd_engine VERSION 0.11.0 LANGUAGES CXX)

# Keep Qt code generation and installation rules local to the parent project.
set(CMAKE_AUTOMOC OFF)
set(CMAKE_AUTORCC OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(CTest)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

option(IH_STATIC_ICU "Link the ICU C library statically (portable packages)" OFF)
option(IH_STATIC_RUNTIME "Link libstdc++/libgcc/libgomp statically" OFF)

add_library(ihengine_core STATIC
  src/util.cpp
  src/json.cpp
  src/json_prefix.cpp
  src/json_schema.cpp
  src/gbnf.cpp
  src/tool_grammar.cpp
  src/sha256.cpp
  src/ggml_types.cpp
  src/mapped_file.cpp
  src/gguf.cpp
  src/architecture.cpp
  src/agent_tools.cpp
  src/chat.cpp
  src/chat_template.cpp
  src/tokenizer.cpp
  src/sampler.cpp
  src/stop.cpp
  src/generation.cpp
  src/batch_scheduler.cpp
  src/plan.cpp
  src/kv_cache.cpp
  src/trace.cpp
  src/model_download.cpp
  src/mcp.cpp
  src/session_crypto.cpp
  src/dequant.cpp
  src/weights.cpp
  src/cpu_pool.cpp
  src/cpu.cpp
  src/batch_cpu.cpp
  src/perplexity.cpp
  src/opencl_probe.cpp
  src/reference.cpp
  src/opencl_runtime.cpp
  src/opencl_ops.cpp
  src/gpu_model.cpp
  src/dspark.cpp
  src/dspark_gpu.cpp
  src/hybrid_model.cpp
  src/opencl_timeline.cpp
  src/scheduler/device_registry.cpp
  src/scheduler/task_graph.cpp
  src/scheduler/cost_model.cpp
  src/scheduler/planner.cpp
  src/http_server.cpp
  src/cli.cpp
)
target_include_directories(ihengine_core PUBLIC src)
target_compile_options(ihengine_core PRIVATE -Wall -Wextra -Wpedantic)

# Content hash of the engine sources, generated at build time (not configure
# time) so provenance cannot go stale after an edit.
file(GLOB_RECURSE IH_SOURCE_FILES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.in"
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen9/*.cl")
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/source_provenance.hpp"
  COMMAND "${CMAKE_COMMAND}"
    "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}"
    "-DOUT=${CMAKE_CURRENT_BINARY_DIR}/source_provenance.hpp"
    "-DBUILD_TYPE=${CMAKE_BUILD_TYPE}"
    "-DVERSION=${PROJECT_VERSION}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/source_provenance.cmake"
  DEPENDS ${IH_SOURCE_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt"
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/source_provenance.cmake"
  COMMENT "Hashing engine sources for provenance"
  VERBATIM)
add_custom_target(ihengine_provenance DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/source_provenance.hpp")
add_dependencies(ihengine_core ihengine_provenance)

# Embed the validated OpenCL C source so the binary does not depend on the
# current working directory or an installed kernels/ directory.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen9/llama_ops.cl")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gen9/llama_ops.cl" IH_LLAMA_OPS_SOURCE)
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/src/opencl_kernel_source.hpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/opencl_kernel_source.hpp"
  @ONLY
)
target_include_directories(ihengine_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# Unicode classification for the byte-level BPE pre-tokenizer. The textual
# rules need real Unicode categories, not the C locale.
find_package(ICU REQUIRED COMPONENTS uc)
if(IH_STATIC_ICU)
  find_file(IH_ICUUC_STATIC NAMES libicuuc.a
    PATHS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "/usr/lib" NO_DEFAULT_PATH)
  find_file(IH_ICUDATA_STATIC NAMES libicudata.a
    PATHS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "/usr/lib" NO_DEFAULT_PATH)
  if(NOT IH_ICUUC_STATIC OR NOT IH_ICUDATA_STATIC)
    message(FATAL_ERROR "IH_STATIC_ICU requested but libicuuc.a/libicudata.a were not found")
  endif()
  target_include_directories(ihengine_core PUBLIC ${ICU_INCLUDE_DIRS})
  find_package(Threads REQUIRED)
  target_link_libraries(ihengine_core PUBLIC ${IH_ICUUC_STATIC} ${IH_ICUDATA_STATIC}
    ${CMAKE_DL_LIBS} Threads::Threads)
else()
  target_link_libraries(ihengine_core PUBLIC ICU::uc)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11)
  # GCC 9/10 still ship std::filesystem in the separate libstdc++fs.
  target_link_libraries(ihengine_core PUBLIC stdc++fs)
endif()

# OpenMP parallelizes CpuMatrix row dot products for both the float32 and the
# quantized CPU paths; without it the matrix loops stay single-threaded.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ihengine_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# CPU inference remains available when the OpenCL SDK is absent.
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
  target_compile_definitions(ihengine_core PUBLIC IH_HAVE_OPENCL=1)
  # The tested platform is OpenCL 3.0 (NEO 23.43) and the kernels are written
  # for OpenCL C 1.2. Pin the client API level so newer Khronos headers cannot
  # silently expose 3.1-only entry points. The loader/driver stay independent.
  target_compile_definitions(ihengine_core PUBLIC CL_TARGET_OPENCL_VERSION=300)
  target_link_libraries(ihengine_core PUBLIC OpenCL::OpenCL)
  message(STATUS "inference-engine: CPU + OpenCL")
else()
  message(STATUS "inference-engine: CPU only (OpenCL SDK unavailable)")
endif()

add_executable(ihengine src/main.cpp)
target_link_libraries(ihengine PRIVATE ihengine_core)
if(IH_STATIC_RUNTIME)
  target_link_options(ihengine PRIVATE -static-libstdc++ -static-libgcc)
endif()

if(BUILD_TESTING)
  add_executable(ihengine_tests tests/test_main.cpp)
  target_link_libraries(ihengine_tests PRIVATE ihengine_core)
  target_compile_options(ihengine_tests PRIVATE -Wall -Wextra)
  target_compile_definitions(ihengine_tests PRIVATE IH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  if(IH_STATIC_RUNTIME)
    target_link_options(ihengine_tests PRIVATE -static-libstdc++ -static-libgcc)
  endif()
  add_test(NAME ihengine_unit COMMAND ihengine_tests)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  install(TARGETS ihengine RUNTIME DESTINATION bin)
  install(FILES docs/ihengine.1 DESTINATION share/man/man1)
  install(FILES README.md DESTINATION share/doc/ihengine)
  install(DIRECTORY docs/ DESTINATION share/doc/ihengine/docs)
else()
  # The CLI is still available via --target ihengine for diagnostics.
  set_property(TARGET ihengine PROPERTY EXCLUDE_FROM_ALL TRUE)
endif()
