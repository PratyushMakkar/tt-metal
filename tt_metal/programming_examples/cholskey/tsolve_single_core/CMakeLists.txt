add_executable(tsolve_single_core)
target_sources(tsolve_single_core PRIVATE tsolve_single_core.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()

target_link_libraries(
    tsolve_single_core
    PRIVATE
        TT::Metalium
        Matmul::Common
)
