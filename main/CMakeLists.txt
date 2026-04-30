idf_component_register(
    SRCS "app_main.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp-dl esp_psram esp_timer
)

# Pick the right .espdl based on the target chip and burn it into the
# `model` flash partition during `idf.py flash`.
if(IDF_TARGET STREQUAL "esp32s3")
    set(MODEL_FILE "${PROJECT_DIR}/models/upydnet_rgb_48x48_s3_int8.espdl")
elseif(IDF_TARGET STREQUAL "esp32p4")
    set(MODEL_FILE "${PROJECT_DIR}/models/upydnet_rgb_48x48_p4_int8.espdl")
endif()

if(MODEL_FILE)
    esptool_py_flash_to_partition(flash "model" "${MODEL_FILE}")
endif()
