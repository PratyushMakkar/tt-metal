add_library(cholskey_common INTERFACE)
add_library(cholskey::Common ALIAS cholskey_common)

target_include_directories(cholskey_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
