# This file was automatically generated for projects
# without default 'CMakeLists.txt' file.

FILE(GLOB_RECURSE app_sources ${CMAKE_SOURCE_DIR}/src/*.*)

idf_component_register(SRCS "csi_collection.c" "wifi_connect.c"
                    PRIV_REQUIRES esp_wifi nvs_flash esp_csi_gain_ctrl
                    INCLUDE_DIRS ".")