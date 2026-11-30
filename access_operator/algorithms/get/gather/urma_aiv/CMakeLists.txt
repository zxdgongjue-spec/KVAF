if(KVAF_ENABLE_AIV_BATCH_GET)
  kvaf_add_aiv_batch_get_kernel(gather
    "${KVAF_AIV_COMMON_INCLUDE_DIR}/gather_prefix_layout.h"
    "${KVAF_AIV_COMMON_INCLUDE_DIR}/gather_span.h")
endif()

if(TARGET kvaf_access_operator AND TARGET kvaf_execute_batch_get_host)
  target_sources(kvaf_execute_batch_get_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/host/gather_batch_get.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/host/execute_gather_batch_get_loader.cpp")
  target_include_directories(kvaf_execute_batch_get_host PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endif()
