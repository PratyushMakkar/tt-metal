// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t src0_addr = get_arg_val<uint32_t>(0);    // A tiles + unit tile + B tiles
    uint32_t src1_addr = get_arg_val<uint32_t>(1);    // Mask tiles
    uint32_t NUM_A_TILES = get_arg_val<uint32_t>(2);  // 10 (lower triangular)
    uint32_t NUM_B_TILES = get_arg_val<uint32_t>(3);  // 4  (RHS vector)
    uint32_t NUM_MASKS = get_arg_val<uint32_t>(4);    // 33
    uint32_t NUM_VECTORS = get_arg_val<uint32_t>(5);  // Number of solves to batch

    // CB indices matching the compute kernel
    constexpr uint32_t cb_id_matrix_a = 0;  // c_0: CB_MATRIX_A
    constexpr uint32_t cb_id_vector_b = 1;  // c_1: CB_VECTOR_B
    constexpr uint32_t cb_id_mask = 5;      // c_5: CB_MASK
    constexpr uint32_t cb_id_unit = 6;      // c_6: CB_UNIT_TILE

    // src0 layout: [NUM_A_TILES A tiles | 1 unit tile | NUM_B_TILES B tiles]
    // src1 layout: [NUM_MASKS mask tiles]
    constexpr auto s0_args = TensorAccessorArgs<0>();
    const auto s0 = TensorAccessor(s0_args, src0_addr, get_tile_size(cb_id_matrix_a));
    constexpr auto s1_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    const auto s1 = TensorAccessor(s1_args, src1_addr, get_tile_size(cb_id_mask));

    // Read A matrix tiles (10 tiles in lower triangular packing) → CB c_0
    for (uint32_t t = 0; t < NUM_A_TILES; t++) {
        cb_reserve_back(cb_id_matrix_a, 1);
        uint32_t l1_write_addr = get_write_ptr(cb_id_matrix_a);
        noc_async_read_tile(t, s0, l1_write_addr);
        noc_async_read_barrier();
        cb_push_back(cb_id_matrix_a, 1);
    }

    // Read unit tile (1 tile of all ones) → CB c_6
    // Unit tile is at index NUM_A_TILES in src0
    cb_reserve_back(cb_id_unit, 1);
    uint32_t l1_write_addr = get_write_ptr(cb_id_unit);
    noc_async_read_tile(NUM_A_TILES, s0, l1_write_addr);
    noc_async_read_barrier();
    cb_push_back(cb_id_unit, 1);

    // Read B vector tiles (4 tiles) → CB c_1
    // B tiles start at index NUM_A_TILES + 1 in src0
    for (uint32_t t = 0; t < NUM_B_TILES; t++) {
        cb_reserve_back(cb_id_vector_b, 1);
        l1_write_addr = get_write_ptr(cb_id_vector_b);
        noc_async_read_tile(NUM_A_TILES + 1 + t, s0, l1_write_addr);
        noc_async_read_barrier();
        cb_push_back(cb_id_vector_b, 1);
    }

    // Read all mask tiles (33 tiles) → CB c_5
    for (uint32_t t = 0; t < NUM_MASKS; t++) {
        cb_reserve_back(cb_id_mask, 1);
        l1_write_addr = get_write_ptr(cb_id_mask);
        noc_async_read_tile(t, s1, l1_write_addr);
        noc_async_read_barrier();
        cb_push_back(cb_id_mask, 1);
    }
}
