add_executable(gemm_multicore_reuse)
target_sources(gemm_multicore_reuse PRIVATE gemm_multicore_reuse.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()

target_link_libraries(
    gemm_multicore_reuse
    PRIVATE
        TT::Metalium
        Matmul::Common
)
