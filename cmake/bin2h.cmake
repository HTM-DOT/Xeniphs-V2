if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE OR NOT DEFINED SYMBOL_NAME)
  message(FATAL_ERROR "bin2h.cmake requires INPUT_FILE, OUTPUT_FILE, and SYMBOL_NAME")
endif()

file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_COUNT "${HEX_LEN} / 2")

string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," C_ARRAY "${HEX_CONTENT}")
string(REGEX REPLACE ",$" "" C_ARRAY "${C_ARRAY}")

get_filename_component(OUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUT_DIR}")

file(WRITE "${OUTPUT_FILE}"
"#pragma once\n"
"#include <cstddef>\n\n"
"inline constexpr unsigned char ${SYMBOL_NAME}[] = {\n"
"${C_ARRAY}\n"
"};\n"
"inline constexpr std::size_t ${SYMBOL_NAME}_size = ${BYTE_COUNT}u;\n"
)
