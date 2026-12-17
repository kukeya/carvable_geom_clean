# Isolated link/load test. Never install this subset as the full solver.
cmake_minimum_required(VERSION 3.20)
project(CollisionTest LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 3.11 EXACT REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B -c "import sysconfig;print(sysconfig.get_path('purelib'))"
    OUTPUT_VARIABLE site OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(src "${CMAKE_CURRENT_SOURCE_DIR}/../../native")
set(nvidia "${site}/nvidia")
find_path(optix optix.h HINTS "$ENV{HOME}/OPTIX/include" REQUIRED)
find_program(nvcc nvcc HINTS /usr/local/cuda-11.8/bin REQUIRED)
add_executable(compile_cuda "${src}/compile_cuda.cpp")
target_include_directories(compile_cuda PRIVATE "${nvidia}/cuda_nvrtc/include")
target_link_libraries(compile_cuda PRIVATE "${nvidia}/cuda_nvrtc/lib/libnvrtc.so.12")
add_custom_command(OUTPUT solid.cubin
    COMMAND compile_cuda "${src}/collision/solid.cu" solid.cubin --gpu-architecture=sm_89 --std=c++11 --ftz=true "-I${src}/collision" --fmad=false
    DEPENDS compile_cuda "${src}/collision/solid.cu" "${src}/collision/triangle.cuh" VERBATIM)
add_custom_command(OUTPUT device.ptx
    COMMAND "${nvcc}" --ptx --fmad=false -std=c++14 -arch=compute_89 "-I${optix}" "${src}/optix/device.cu" -o device.ptx
    DEPENDS "${src}/optix/device.cu" "${src}/optix/params.h" VERBATIM)
foreach(file solid.cubin device.ptx)
    add_custom_command(OUTPUT "${file}.o" COMMAND "${CMAKE_LINKER}" -r -b binary "${file}" -o "${file}.o" DEPENDS "${file}" VERBATIM)
endforeach()
add_library(collision_test SHARED "${src}/bindings/operators.cpp" "${src}/optix/host.cpp" solid.cubin.o device.ptx.o)
target_compile_definitions(collision_test PRIVATE CG_COLLISION_TEST_ONLY)
target_include_directories(collision_test PRIVATE "${optix}" "${nvidia}/cuda_runtime/include" "${nvidia}/cuda_nvcc/include" "${site}/torch/include" "${site}/torch/include/torch/csrc/api/include")
target_link_libraries(collision_test PRIVATE cuda "${nvidia}/cuda_runtime/lib/libcudart.so.12" dl "${site}/torch/lib/libtorch_cpu.so" "${site}/torch/lib/libc10.so")
target_link_options(collision_test PRIVATE -Wl,-z,noexecstack)

# Compare both CUDA source bodies on CPU, without a CUDA context.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/baseline")
foreach(file solid.cu triangle.cuh)
    execute_process(COMMAND git show "phase2-profiler-ready:native/collision/${file}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/baseline/${file}"
        COMMAND_ERROR_IS_FATAL ANY)
endforeach()
add_library(cpu_compare SHARED cpu_compare.cpp)
target_include_directories(cpu_compare PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${src}/collision")
target_compile_options(cpu_compare PRIVATE -ffp-contract=off)
