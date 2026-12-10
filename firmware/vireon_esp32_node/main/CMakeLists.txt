get_filename_component(VW_NODE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(VW_EDGE_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../../vireon_edge_model" ABSOLUTE)

idf_component_register(
    SRCS
        "main.c"
        "${VW_NODE_DIR}/vireon_features.c"
        "${VW_NODE_DIR}/vireon_security.c"
        "${VW_EDGE_MODEL_DIR}/vireon_model.c"
    INCLUDE_DIRS
        "."
        "${VW_NODE_DIR}"
        "${VW_EDGE_MODEL_DIR}"
    REQUIRES
        esp_adc
        driver
        mbedtls
        efuse
        esp_hw_support
        esp_timer
        bootloader_support
)

target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu99 -Wall -Wextra)
