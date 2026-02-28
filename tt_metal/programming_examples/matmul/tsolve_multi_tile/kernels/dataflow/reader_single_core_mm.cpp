// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "debug/dprint.h"

void kernel_main() {
    uint32_t src0_addr = get_arg_val<uint32_t>(0);
    uint32_t src1_addr = get_arg_val<uint32_t>(1);
    uint32_t Mt = get_arg_val<uint32_t>(2);
    uint32_t Kt = get_arg_val<uint32_t>(3);
    uint32_t NUM_MASKS = get_arg_val<uint32_t>(4);
    uint32_t NUM_VECTORS = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_id_inA = 0;
    constexpr uint32_t cb_id_inB = 1;
    constexpr uint32_t cb_id_mask = 2;
    constexpr uint32_t cb_id_in0 = 3;

    uint32_t idx_cb_map[] = {cb_id_inA, cb_id_in0, cb_id_inB};

    constexpr auto s0_args = TensorAccessorArgs<0>();
    const auto s0 = TensorAccessor(s0_args, src0_addr, get_tile_size(cb_id_in0));
    constexpr auto s1_args = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    const auto s1 = TensorAccessor(s1_args, src1_addr, get_tile_size(cb_id_mask));

    for (uint32_t vec = 0; vec < NUM_VECTORS; vec++) {
        // Read 3 src0 tiles: A (tile 0), ones (tile 1), B (tile 2)
        for (uint32_t mt = 0; mt < 3; mt++) {
            cb_reserve_back(idx_cb_map[mt], 1);
            uint32_t l1_write_addr_in0 = get_write_ptr(idx_cb_map[mt]);
            noc_async_read_tile(mt, s0, l1_write_addr_in0);
            noc_async_read_barrier();
            cb_push_back(idx_cb_map[mt], 1);
        }

        // Read all masks
        for (uint32_t mask_idx = 0; mask_idx < NUM_MASKS; mask_idx++) {
            cb_reserve_back(cb_id_mask, 1);
            uint32_t l1_write_addr_in1 = get_write_ptr(cb_id_mask);
            noc_async_read_tile(mask_idx, s1, l1_write_addr_in1);
            noc_async_read_barrier();
            cb_push_back(cb_id_mask, 1);
        }
    }
}
