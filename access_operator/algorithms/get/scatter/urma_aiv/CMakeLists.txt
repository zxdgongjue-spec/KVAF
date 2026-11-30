if(KVAF_ENABLE_AIV_BATCH_GET)
  kvaf_add_aiv_batch_get_kernel(scatter
    "${CMAKE_CURRENT_SOURCE_DIR}/kernel/scatter_mailbox_kernel.h"
    "${KVAF_SIMT_API_DIR}/simt_api/device_functions.h"
    "${KVAF_AIV_COMMON_INCLUDE_DIR}/scatter_batch_get_profile.h"
    "${KVAF_AIV_COMMON_INCLUDE_DIR}/cpu_push_get_abi.h")
endif()

if(TARGET kvaf_access_operator AND TARGET kvaf_execute_batch_get_host)
  target_sources(kvaf_execute_batch_get_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/host/scatter_batch_get.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host/execute_scatter_batch_get_loader.cpp")
  target_include_directories(kvaf_execute_batch_get_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()
