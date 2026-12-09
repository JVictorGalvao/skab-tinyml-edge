cmake_minimum_required(VERSION 3.13)

if(NOT DEFINED PICO_BOARD)
    set(PICO_BOARD pico_w CACHE STRING "Board type")
endif()

if(NOT DEFINED PICO_SDK_PATH)
    if(DEFINED ENV{PICO_SDK_PATH})
        set(PICO_SDK_PATH "$ENV{PICO_SDK_PATH}")
    else()
        set(PICO_SDK_PATH "$ENV{HOME}/pico/pico-sdk")
    endif()
endif()

if(NOT DEFINED PICO_TFLMICRO_PATH)
    if(DEFINED ENV{PICO_TFLMICRO_PATH})
        set(PICO_TFLMICRO_PATH "$ENV{PICO_TFLMICRO_PATH}")
    else()
        set(PICO_TFLMICRO_PATH "$ENV{HOME}/pico/pico-tflmicro")
    endif()
endif()

include("${PICO_SDK_PATH}/external/pico_sdk_import.cmake")

project(skab_edge_bench C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Usa pioasm pre-compilado (contorna falta de <cstdint> no GCC 15 do host no pico-sdk 2.1.0)
if(EXISTS "$ENV{HOME}/pico/pioasm/pioasm" AND NOT TARGET pioasm)
    add_executable(pioasm IMPORTED GLOBAL)
    set_property(TARGET pioasm PROPERTY IMPORTED_LOCATION "$ENV{HOME}/pico/pioasm/pioasm")
endif()

pico_sdk_init()

# Extrai apenas a definicao da biblioteca estatica pico-tflmicro (sem examples/tests)
file(READ "${PICO_TFLMICRO_PATH}/CMakeLists.txt" PICO_TFLMICRO_RAW)
string(FIND "${PICO_TFLMICRO_RAW}" "add_library(pico-tflmicro STATIC)" TFLM_START)
string(FIND "${PICO_TFLMICRO_RAW}" "add_library(pico-tflmicro_test STATIC)" TFLM_END)
if(TFLM_START LESS 0 OR TFLM_END LESS 0)
    message(FATAL_ERROR "Nao foi possivel localizar biblioteca pico-tflmicro em ${PICO_TFLMICRO_PATH}/CMakeLists.txt")
endif()
math(EXPR TFLM_LEN "${TFLM_END} - ${TFLM_START}")
string(SUBSTRING "${PICO_TFLMICRO_RAW}" ${TFLM_START} ${TFLM_LEN} PICO_TFLMICRO_LIB_BLOCK)
string(REPLACE "\${CMAKE_CURRENT_LIST_DIR}" "${PICO_TFLMICRO_PATH}" PICO_TFLMICRO_LIB_BLOCK "${PICO_TFLMICRO_LIB_BLOCK}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated_pico_tflmicro.cmake" "${PICO_TFLMICRO_LIB_BLOCK}")
include("${CMAKE_CURRENT_BINARY_DIR}/generated_pico_tflmicro.cmake")

# Alvo 1: Benchmark offline puro (Etapa 5)
add_executable(skab_edge_bench
    src/main.cpp
)

target_include_directories(skab_edge_bench PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/include"
)

target_compile_options(skab_edge_bench PRIVATE
    -O2
    -fno-rtti
    -fno-exceptions
    -fno-threadsafe-statics
)

target_link_libraries(skab_edge_bench
    pico_stdlib
    hardware_gpio
    pico-tflmicro
)

pico_enable_stdio_usb(skab_edge_bench 1)
pico_enable_stdio_uart(skab_edge_bench 0)

pico_add_extra_outputs(skab_edge_bench)

# Alvo 2: Firmware completo BitDogLab (Wi-Fi + HTTPS Cloud Run + MQTT + OLED + Buzzer)
add_executable(skab_bitdoglab_demo
    src/bitdoglab_main.cpp
    src/ssd1306.cpp
    src/net_client.cpp
)

target_include_directories(skab_bitdoglab_demo PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/include"
    "${CMAKE_CURRENT_LIST_DIR}/src"
)

target_compile_options(skab_bitdoglab_demo PRIVATE
    -O2
    -fno-rtti
    -fno-exceptions
    -fno-threadsafe-statics
)

target_link_libraries(skab_bitdoglab_demo
    pico_stdlib
    hardware_gpio
    hardware_i2c
    hardware_pwm
    pico-tflmicro
    pico_cyw43_arch_lwip_threadsafe_background
    pico_lwip_mbedtls
    pico_mbedtls
    pico_lwip_mqtt
)

pico_enable_stdio_usb(skab_bitdoglab_demo 1)
pico_enable_stdio_uart(skab_bitdoglab_demo 0)

pico_add_extra_outputs(skab_bitdoglab_demo)
