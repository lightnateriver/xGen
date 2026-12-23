cmake_minimum_required(VERSION 3.16)
project(H3_FA_M6_DUAL_MXFP4_A5)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SOC_VERSION "Ascend950DT_9582" CACHE STRING "Target Ascend SoC")
if(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}")
    set(_DEFAULT_CANN_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
elseif(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}")
    set(_DEFAULT_CANN_PATH "$ENV{ASCEND_HOME_PATH}")
else()
    set(_DEFAULT_CANN_PATH "/usr/local/Ascend/cann-9.3.0.P253")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${_DEFAULT_CANN_PATH}" CACHE PATH "CANN package root")
set(RUN_MODE "npu" CACHE STRING "Run mode")
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(kernels STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/h3_fa_m6_kernel.cpp"
)

if(NOT DEFINED H3_M6_QUANT_MODE)
    set(H3_M6_QUANT_MODE 9)
endif()
if(NOT DEFINED H3_M6_SPEC_HI)
    set(H3_M6_SPEC_HI "0x6C00U")
endif()
if(NOT DEFINED H3_M6_SPEC_LO)
    set(H3_M6_SPEC_LO 0)
endif()
ascendc_compile_definitions(kernels PRIVATE
    H3_M6_QUANT_MODE=${H3_M6_QUANT_MODE}
    H3_M6_SPEC_HI=${H3_M6_SPEC_HI}
    H3_M6_SPEC_LO=${H3_M6_SPEC_LO}
)

ascendc_include_directories(kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party_fa"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party_fa/wholeport"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/runtime"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof"
)

execute_process(
    COMMAND python3 -c "import os,importlib.util as u; print(os.path.dirname(u.find_spec('torch').origin))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_PATH
)
execute_process(
    COMMAND python3 -c "import os,importlib.util as u; print(os.path.dirname(u.find_spec('torch_npu').origin))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_NPU_PATH
)
execute_process(
    COMMAND python3 -c "import sysconfig; print(sysconfig.get_path('include') or '')"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE PYTHON_INCLUDE_DIR
)
execute_process(
    COMMAND python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE PYTHON_EXTENSION_SUFFIX
)

add_library(h3_fa_m6_ext SHARED "${CMAKE_CURRENT_SOURCE_DIR}/pybind11.cpp")
target_include_directories(h3_fa_m6_ext PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party_fa"
    "${TORCH_NPU_PATH}/include"
    "${TORCH_PATH}/include"
    "${TORCH_PATH}/include/torch/csrc/api/include"
    "${PYTHON_INCLUDE_DIR}"
)
target_link_directories(h3_fa_m6_ext PRIVATE
    "${TORCH_PATH}/lib"
    "${TORCH_NPU_PATH}/lib"
)
target_link_libraries(h3_fa_m6_ext PRIVATE
    kernels
    torch
    torch_python
    torch_npu
    m
    dl
)
target_compile_definitions(h3_fa_m6_ext PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
set_target_properties(h3_fa_m6_ext PROPERTIES
    OUTPUT_NAME h3_fa_m6_ext
    PREFIX ""
    SUFFIX "${PYTHON_EXTENSION_SUFFIX}"
)
