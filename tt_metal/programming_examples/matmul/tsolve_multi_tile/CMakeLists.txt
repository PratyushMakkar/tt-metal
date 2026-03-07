add_executable(tsolve_multi_tile)
target_sources(tsolve_multi_tile PRIVATE tsolve_multi_tile.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()

target_link_libraries(
    tsolve_multi_tile
    PRIVATE
        TT::Metalium
        Matmul::Common
)
