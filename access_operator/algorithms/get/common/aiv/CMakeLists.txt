if(KVAF_ENABLE_AIV_BATCH_GET)
  get_filename_component(KVAF_ACCESS_OPERATOR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  set(KVAF_AIV_GET_SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  set(KVAF_AIV_ALGORITHM_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../direct/urma_aiv/include")
  set(KVAF_AIV_ALGORITHM_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
  get_filename_component(KVAF_AIV_COMMON_INCLUDE_DIR
    "${KVAF_ACCESS_OPERATOR_SOURCE_DIR}/../common/include" ABSOLUTE)
  include("${KVAF_ACCESS_OPERATOR_SOURCE_DIR}/cmake/aiv_toolchain.cmake")
  list(APPEND KVAF_KERNEL_INCLUDES "-I${KVAF_AIV_ALGORITHM_INCLUDE_DIR}" "-I${KVAF_ACCESS_OPERATOR_SOURCE_DIR}/include")
endif()

# Each algorithm is linked independently because its AscendC object supplies SDK globals.
function(kvaf_add_aiv_batch_get_kernel mode)
  set(stem kvaf_${mode}_batch_get)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/kernel/execute_${mode}_batch_get_aiv.asc")
  set(object "${CMAKE_CURRENT_BINARY_DIR}/${stem}_kernels.o")
  set(temporary "${CMAKE_CURRENT_BINARY_DIR}/${stem}.tmp.o")
  set(installed "${KVAF_AIV_ALGORITHM_BIN_DIR}/${stem}_kernels.o")
  add_custom_command(
    OUTPUT "${object}" "${installed}"
    COMMAND ${KVAF_AIV_COMPILER_COMMAND} -c -x cce -O2 "${source}" -o "${temporary}"
            ${KVAF_AIV_COMPILE_OPTIONS} ${KVAF_KERNEL_INCLUDES}
            "-I${KVAF_AIV_COMMON_INCLUDE_DIR}" "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-I${KVAF_AIV_GET_SHARED_DIR}/include" "-I${KVAF_AIV_GET_SHARED_DIR}/kernel"
    COMMAND "${KVAF_LLD}" ${KVAF_AIV_LINK_OPTIONS} "${temporary}" -o "${object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${KVAF_AIV_ALGORITHM_BIN_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${object}" "${installed}"
    DEPENDS "${source}"
            ${KVAF_AIV_TOOLCHAIN_FILES}
            "${KVAF_AIV_ALGORITHM_INCLUDE_DIR}/batch_get_abi.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/${mode}_batch_get_abi.h"
            "${KVAF_AIV_GET_SHARED_DIR}/include/batch_get_status_abi.h"
            "${KVAF_AIV_GET_SHARED_DIR}/kernel/batch_get_kernel_common.h"
            "${KVAF_AIV_COMMON_INCLUDE_DIR}/get_window.h"
            "${KVAF_SIMT_API_DIR}/simt_api/device_atomic_functions.h"
            ${ARGN}
    VERBATIM)
  add_custom_target(${stem}_kernel DEPENDS "${object}" "${installed}")
endfunction()

add_subdirectory("../../gather/urma_aiv" "${CMAKE_CURRENT_BINARY_DIR}/gather")
add_subdirectory("../../scatter/urma_aiv" "${CMAKE_CURRENT_BINARY_DIR}/scatter")

if(KVAF_ENABLE_AIV_BATCH_GET)
  add_custom_target(kvaf_batch_get_kernels ALL)
  add_dependencies(kvaf_batch_get_kernels kvaf_execute_batch_get_kernel
    kvaf_gather_batch_get_kernel kvaf_scatter_batch_get_kernel)
  if(TARGET kvaf_execute_batch_get_host)
    add_dependencies(kvaf_execute_batch_get_host kvaf_batch_get_kernels)
  endif()
endif()

if(TARGET kvaf_access_operator AND TARGET kvaf_execute_batch_get_host)
  target_include_directories(kvaf_execute_batch_get_host
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/host")
endif()
