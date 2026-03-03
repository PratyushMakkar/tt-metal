add_executable(cholskey_single_core)
target_sources(cholskey_single_core PRIVATE cholskey_single_core.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()

target_link_libraries(
    cholskey_single_core
    PRIVATE
        TT::Metalium
        Matmul::Common
)
