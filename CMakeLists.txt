cmake_minimum_required(VERSION 3.24)
project(XeniphsV2 LANGUAGES CXX RC)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate Windows SDK dxc.exe
find_program(DXC_EXECUTABLE
    NAMES dxc dxc.exe
    HINTS
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/x64"
    REQUIRED
)
message(STATUS "Found DXC: ${DXC_EXECUTABLE}")

find_program(FXC_EXECUTABLE
    NAMES fxc fxc.exe
    HINTS
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/x64"
    REQUIRED
)
message(STATUS "Found FXC: ${FXC_EXECUTABLE}")

set(GENERATED_SHADER_DIR "${CMAKE_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${GENERATED_SHADER_DIR}")

function(add_hlsl_header TARGET_LIST SHADER_FILE ENTRY_POINT PROFILE SYMBOL_NAME EXTRA_FLAGS)
    set(CSO_FILE "${GENERATED_SHADER_DIR}/${SYMBOL_NAME}.cso")
    set(HDR_FILE "${GENERATED_SHADER_DIR}/${SYMBOL_NAME}.h")
    set(ABS_SHADER "${CMAKE_SOURCE_DIR}/${SHADER_FILE}")

    separate_arguments(FLAG_LIST NATIVE_COMMAND "${EXTRA_FLAGS}")

    add_custom_command(
        OUTPUT "${CSO_FILE}"
        COMMAND "${DXC_EXECUTABLE}" -E "${ENTRY_POINT}" -T "${PROFILE}" -O3 ${FLAG_LIST} -Fo "${CSO_FILE}" "${ABS_SHADER}"
        DEPENDS "${ABS_SHADER}" "${CMAKE_SOURCE_DIR}/shaders/cnn_common.hlsli"
        COMMENT "Compiling HLSL ${SHADER_FILE} (${ENTRY_POINT}, ${PROFILE}, ${EXTRA_FLAGS})"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${HDR_FILE}"
        COMMAND "${CMAKE_COMMAND}"
            -DINPUT_FILE=${CSO_FILE}
            -DOUTPUT_FILE=${HDR_FILE}
            -DSYMBOL_NAME=${SYMBOL_NAME}
            -P "${CMAKE_SOURCE_DIR}/cmake/bin2h.cmake"
        DEPENDS "${CSO_FILE}" "${CMAKE_SOURCE_DIR}/cmake/bin2h.cmake"
        COMMENT "Embedding shader ${SYMBOL_NAME}.h"
        VERBATIM
    )
    list(APPEND ${TARGET_LIST} "${HDR_FILE}")
    set(${TARGET_LIST} "${${TARGET_LIST}}" PARENT_SCOPE)
endfunction()

function(add_fxc_header TARGET_LIST SHADER_FILE ENTRY_POINT PROFILE SYMBOL_NAME)
    set(CSO_FILE "${GENERATED_SHADER_DIR}/${SYMBOL_NAME}.cso")
    set(HDR_FILE "${GENERATED_SHADER_DIR}/${SYMBOL_NAME}.h")
    set(ABS_SHADER "${CMAKE_SOURCE_DIR}/${SHADER_FILE}")

    add_custom_command(
        OUTPUT "${CSO_FILE}"
        COMMAND "${FXC_EXECUTABLE}" /nologo /E "${ENTRY_POINT}" /T "${PROFILE}" /O3 /Fo "${CSO_FILE}" "${ABS_SHADER}"
        DEPENDS "${ABS_SHADER}"
        COMMENT "Compiling DXBC ${SHADER_FILE} (${ENTRY_POINT}, ${PROFILE})"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${HDR_FILE}"
        COMMAND "${CMAKE_COMMAND}"
            -DINPUT_FILE=${CSO_FILE}
            -DOUTPUT_FILE=${HDR_FILE}
            -DSYMBOL_NAME=${SYMBOL_NAME}
            -P "${CMAKE_SOURCE_DIR}/cmake/bin2h.cmake"
        DEPENDS "${CSO_FILE}" "${CMAKE_SOURCE_DIR}/cmake/bin2h.cmake"
        COMMENT "Embedding shader ${SYMBOL_NAME}.h"
        VERBATIM
    )
    list(APPEND ${TARGET_LIST} "${HDR_FILE}")
    set(${TARGET_LIST} "${${TARGET_LIST}}" PARENT_SCOPE)
endfunction()

set(CORE_SHADER_HEADERS "")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/easu.hlsl" "CSMain" "cs_6_2" "kShaderEasuFp16" "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/easu.hlsl" "CSMain" "cs_6_2" "kShaderEasuFp32" "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_edge.hlsl"    "CSMain" "cs_6_2" "kShaderSmaaEdgeFp16"    "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_edge.hlsl"    "CSMain" "cs_6_2" "kShaderSmaaEdgeFp32"    "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_weights.hlsl" "CSMain" "cs_6_2" "kShaderSmaaWeightsFp16" "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_weights.hlsl" "CSMain" "cs_6_2" "kShaderSmaaWeightsFp32" "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_blend.hlsl"   "CSMain" "cs_6_2" "kShaderSmaaBlendFp16"   "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/smaa_blend.hlsl"   "CSMain" "cs_6_2" "kShaderSmaaBlendFp32"   "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer1.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL1Fp16"    "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer1.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL1Fp32"    "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer2.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL2Fp16"    "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer2.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL2Fp32"    "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer3.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL3Fp16"    "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_layer3.hlsl"      "CSMain" "cs_6_2" "kShaderCnnL3Fp32"    "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_reconstruct.hlsl" "CSMain" "cs_6_2" "kShaderCnnReconFp16" "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/cnn_reconstruct.hlsl" "CSMain" "cs_6_2" "kShaderCnnReconFp32" "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/rcas.hlsl" "VSMain" "vs_6_2" "kShaderRcasVs" "")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/rcas.hlsl" "PSMain" "ps_6_2" "kShaderRcasFp16" "-enable-16bit-types -D USE_FP16=1")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/rcas.hlsl" "PSMain" "ps_6_2" "kShaderRcasFp32" "-D USE_FP16=0")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/hud.hlsl"  "VSMain" "vs_6_2" "kShaderHudVs" "")
add_hlsl_header(CORE_SHADER_HEADERS "shaders/hud.hlsl"  "PSMain" "ps_6_2" "kShaderHudPs" "")

set(BENCH_SHADER_HEADERS "")
add_fxc_header(BENCH_SHADER_HEADERS "shaders/bench_scenes.hlsl" "VSMain" "vs_5_0" "kShaderBenchVs")
add_fxc_header(BENCH_SHADER_HEADERS "shaders/bench_scenes.hlsl" "PSMain" "ps_5_0" "kShaderBenchPs")

add_custom_target(xeniphs_shaders DEPENDS ${CORE_SHADER_HEADERS} ${BENCH_SHADER_HEADERS})

set(COMMON_WIN_LIBS
    d3d12
    d3d11
    dxgi
    dcomp
    d2d1
    dwrite
    dwmapi
    avrt
    winmm
    comctl32
    comdlg32
    windowscodecs
    windowsapp
)

add_library(xeniphs_core STATIC
    src/common/gpu_selector.cpp
    src/common/metrics.cpp
    src/common/preset_io.cpp
    src/upscaler/d3d12_upscaler.cpp
    src/upscaler/wgc_capture.cpp
    src/upscaler/overlay_window.cpp
    src/upscaler/upscale_session.cpp
    ${CORE_SHADER_HEADERS}
)
add_dependencies(xeniphs_core xeniphs_shaders)
target_include_directories(xeniphs_core PUBLIC
    "${CMAKE_SOURCE_DIR}/src"
    "${GENERATED_SHADER_DIR}"
)
target_compile_definitions(xeniphs_core PUBLIC UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(xeniphs_core PRIVATE /W4 /permissive- /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
target_link_libraries(xeniphs_core PUBLIC ${COMMON_WIN_LIBS})

add_executable(xeniphs WIN32
    src/app/main.cpp
    src/app/live_tuner_window.cpp
    src/common/app_manifest.xml
)
target_compile_options(xeniphs PRIVATE /W4 /permissive- /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
target_link_libraries(xeniphs PRIVATE xeniphs_core)

add_executable(xeniphs_bench
    src/bench/bench_main.cpp
    src/bench/scene_renderer.cpp
    src/bench/cross_adapter_bridge.cpp
    src/common/app_manifest.xml
    ${BENCH_SHADER_HEADERS}
)
add_dependencies(xeniphs_bench xeniphs_shaders)
target_include_directories(xeniphs_bench PRIVATE "${GENERATED_SHADER_DIR}")
target_compile_options(xeniphs_bench PRIVATE /W4 /permissive- /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
target_link_libraries(xeniphs_bench PRIVATE xeniphs_core)

add_executable(xeniphs_ocr
    src/tools/ocr_eval.cpp
    src/common/app_manifest.xml
)
target_include_directories(xeniphs_ocr PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(xeniphs_ocr PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(xeniphs_ocr PRIVATE /W4 /permissive- /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
target_link_libraries(xeniphs_ocr PRIVATE windowsapp)

add_executable(xeniphs_tests
    tests/test_unit.cpp
    src/common/app_manifest.xml
)
target_compile_options(xeniphs_tests PRIVATE /W4 /permissive- /EHsc /utf-8 $<$<CONFIG:Release>:/O2>)
target_link_libraries(xeniphs_tests PRIVATE xeniphs_core)
