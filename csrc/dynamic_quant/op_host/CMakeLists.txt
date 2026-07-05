# =============================================================================
# CMakeLists.txt for dynamic_quant op_host
# Adapted from ops-nn to match vllm-ascend build framework
# =============================================================================

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        dynamic_quant_def.cpp
    )
    add_ops_compile_options(
        OP_NAME DynamicQuant
        OPTIONS --cce-auto-sync=on
                -Wno-deprecated-declarations
                -Werror
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE dynamic_quant ACLNNTYPE aclnn_exclude)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
