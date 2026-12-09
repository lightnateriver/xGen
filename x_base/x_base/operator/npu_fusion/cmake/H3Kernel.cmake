include_guard(GLOBAL)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# Use importlib.util.find_spec instead of importing torch/torch_npu so Ascend
# driver init logs (e.g. DrvMngGetConsoleLogLevel) never pollute CMake paths.
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util, os; spec = importlib.util.find_spec('torch'); assert spec and spec.origin; print(os.path.join(os.path.dirname(spec.origin), 'share', 'cmake'))"
                OUTPUT_VARIABLE TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE TORCH_STATUS)
if(NOT TORCH_STATUS EQUAL 0 OR "${TORCH_PREFIX}" STREQUAL "")
    message(FATAL_ERROR "Cannot locate torch with ${Python3_EXECUTABLE}")
endif()
find_package(Torch REQUIRED HINTS ${TORCH_PREFIX})
execute_process(COMMAND ${Python3_EXECUTABLE} -c "import importlib.util, os; spec = importlib.util.find_spec('torch_npu'); assert spec and spec.origin; print(os.path.dirname(spec.origin))"
                OUTPUT_VARIABLE NPU_PATH OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE NPU_STATUS)
if(NOT NPU_STATUS EQUAL 0 OR "${NPU_PATH}" STREQUAL "")
    message(FATAL_ERROR "Cannot locate torch_npu with ${Python3_EXECUTABLE}")
endif()

# Ascend 910B1 / 910B2 / 910B2C / 910B3 / 910B4 / 910C (Ascend910_93*) share dav-2201.
set(H3_NPU_ARCH "$ENV{H3_NPU_ARCH}")
if("${H3_NPU_ARCH}" STREQUAL "")
    set(H3_NPU_ARCH "dav-2201")
endif()

function(h3_add_kernel target source)
    add_library(${target} SHARED ${source})
    target_include_directories(${target} PRIVATE ${TORCH_INCLUDE_DIRS} ${NPU_PATH}/include "$ENV{ASCEND_HOME_PATH}/include")
    target_link_directories(${target} PRIVATE ${NPU_PATH}/lib "$ENV{ASCEND_HOME_PATH}/lib64")
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} torch_npu ascendcl ascendc_runtime tiling_api register platform unified_dlog dl m graph_base)
    target_compile_options(${target} PRIVATE ${TORCH_CXX_FLAGS} $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${H3_NPU_ARCH}>)
endfunction()
