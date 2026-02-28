// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "debug/dprint.h"

#include "compute_kernel_api/common.h"
#include "compute_kernel_api/eltwise_binary_sfpu.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/tile_move_copy.h"

#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/transpose_wh.h"
#include "compute_kernel_api/binary_bitwise_sfpu.h"
#include "compute_kernel_api/eltwise_unary/clamp.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"
#include "compute_kernel_api/cumsum.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/binary_bitwise_sfpu.h"
#include "compute_kernel_api/transpose_wh_dest.h"
#include "compute_kernel_api/copy_dest_values.h"
#include "compute_kernel_api/reshuffle.h"
#include "hostdevcommon/kernel_structs.h"

#include "compute_kernel_api/cb_api.h"

using std::uint32_t;

ALWI void tsolve_routine(
    const tt::CBIndex cb_inA = tt::CBIndex::c_0,
    const tt::CBIndex cb_inB = tt::CBIndex::c_1,
    const tt::CBIndex cb_mask = tt::CBIndex::c_2,
    const tt::CBIndex cb_in0 = tt::CBIndex::c_3,
    const tt::CBIndex cb_interm = tt::CBIndex::c_4,
    const tt::CBIndex cb_out = tt::CBIndex::c_16) {
    constexpr uint32_t DIM = 32;
    // ------------------------------------ MATH Phase -------------------------------- //
    tile_regs_acquire();

    // Wait for matrices A(0)/B(1)
    unary_op_init_common(cb_mask, cb_mask);
    copy_tile_to_dst_init_short(cb_mask);
    // cb_wait_front(cb_mask, 1);
    copy_tile(cb_mask, 0, 0);
    // cb_pop_front(cb_mask, 1);

    unary_op_init_common(cb_inA, cb_inA);
    copy_tile_to_dst_init_short(cb_inA);
    cb_wait_front(cb_inA, 1);
    copy_tile(cb_inA, 0, 1);
    cb_pop_front(cb_inA, 1);

    binary_op_init_common(cb_mask, cb_inA, cb_interm);  // Unpack, Math,
    binary_bitwise_tile_init();
    bitwise_and_uint16_binary_tile(0, 1, 0);

    tile_regs_commit();
    // ------------------------------------ END MATH Phase -------------------------------- //

    // ------ PACKER THREAD -------- //
    tile_regs_wait();

    cb_reserve_back(cb_interm, 3);
    pack_tile(0, cb_interm);  // Pack diagonal masked
    pack_tile(1, cb_interm);  // Pack A
    pack_tile(2, cb_interm);
    cb_push_back(cb_interm, 3);

    tile_regs_release();
    // ------ END PACKER THREAD -------- //

    // ------------------------------------ MATH Phase -------------------------------- //
    tile_regs_acquire();

    cb_wait_front(cb_interm, 3);

    // Creating divisor where the all elements are the diagonal
    cb_wait_front(cb_in0, 1);
    mm_init(cb_in0, cb_interm, cb_out);
    matmul_tiles(cb_interm, cb_in0, 0, 0, 0, false);
    cb_pop_front(cb_in0, 1);

    // Creating A within Ax=B
    unary_op_init_common(cb_interm, cb_interm);
    copy_tile_to_dst_init_short(cb_interm);
    copy_tile(cb_interm, 1, 1);

    binary_op_init_common(cb_interm, cb_in0, cb_out);
    div_binary_tile_init();
    div_binary_tile(1, 0, 1);

    // Creating B within Ax=B
    cb_wait_front(cb_inB, 1);
    unary_op_init_common(cb_inB, cb_inB);
    copy_tile_to_dst_init_short(cb_inB);
    copy_tile(cb_inB, 0, 2);

    binary_op_init_common(cb_inB, cb_in0, cb_out);
    div_binary_tile_init();
    div_binary_tile(2, 0, 2);
    cb_pop_front(cb_inB, 1);

    cb_pop_front(cb_interm, 3);
    tile_regs_commit();
    // // ------------------------------------ END MATH Phase -------------------------------- //

    // // ------ PACKER THREAD -------- //
    tile_regs_wait();

    cb_reserve_back(cb_interm, 3);
    pack_tile(1, cb_interm);  // Pack A [0]
    pack_tile(2, cb_interm);  // Pack B [1]
    pack_tile(3, cb_interm);  // Pack X (currently 0) [2]
    cb_push_back(cb_interm, 3);

    tile_regs_release();
    // // ------ END PACKER THREAD -------- //

    // We now have the final loop. We perform Ax and then do B - Ax, followed by a mask.
    const size_t LOOP_COUNT = 32;
    for (size_t i = 0; i < LOOP_COUNT; i++) {
        // ------------------------------------ MATH Phase -------------------------------- //
        tile_regs_acquire();

        cb_wait_front(cb_interm, 3);

        // Perform Ax
        mm_init(cb_interm, cb_interm, cb_out);
        matmul_tiles(cb_interm, cb_interm, 0, 2, 0, false);

        // Bring in B
        unary_op_init_common(cb_interm, cb_interm);
        copy_tile_to_dst_init_short(cb_interm);
        copy_tile(cb_interm, 1, 1);

        // Perform B-Ax
        binary_op_init_common(cb_interm, cb_interm, cb_out);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 2);

        // Copy the mask
        unary_op_init_common(cb_mask, cb_mask);
        copy_tile_to_dst_init_short(cb_mask);
        // cb_wait_front(cb_mask, 1);
        copy_tile(cb_mask, i + 1, 3);
        // cb_pop_front(cb_mask, 1);

        // Store the obtained column in 2
        binary_op_init_common(cb_mask, cb_interm, cb_interm);  // Unpack, Math,
        binary_bitwise_tile_init();
        bitwise_and_uint16_binary_tile(3, 2, 2);

        // Bring in X
        unary_op_init_common(cb_interm, cb_interm);
        copy_tile_to_dst_init_short(cb_interm);
        copy_tile(cb_interm, 2, 3);

        binary_op_init_common(cb_interm, cb_interm, cb_out);
        add_binary_tile_init();
        add_binary_tile(3, 2, 2);

        unary_op_init_common(cb_interm, cb_interm);
        copy_tile_to_dst_init_short(cb_interm);
        copy_tile(cb_interm, 0, 0);

        cb_pop_front(cb_interm, 3);

        tile_regs_commit();
        // ------------------------------------ END MATH Phase -------------------------------- //
        tile_regs_wait();

        cb_reserve_back(cb_interm, 3);
        pack_tile(0, cb_interm);  // Pack A
        pack_tile(1, cb_interm);  // Pack B
        pack_tile(2, cb_interm);  // Pack X
        cb_push_back(cb_interm, 3);

        if (i == LOOP_COUNT - 1) {
            cb_reserve_back(cb_out, 1);
            pack_tile(2, cb_out);
            cb_push_back(cb_out, 1);
        }

        tile_regs_release();
    }

    // Pop the leftover [A_norm, B_norm, X] from cb_interm before next vector
    cb_wait_front(cb_interm, 3);
    cb_pop_front(cb_interm, 3);
}

ALWI void cholskey_subroutine(
    const tt::CBIndex chol_cb,
    const tt::CBIndex mask_cb,
    const tt::CBIndex output_cb,
    const bool is_last = false,
    const tt::CBIndex interm_cb_index = tt::CBIndex::c_2) {
    constexpr uint32_t CHOL_DEST_IDX = 0;
    constexpr uint32_t SCRATCH_DEST_IDX = 1;
    constexpr uint32_t SCRATCH_DEST1_IDX = 2;
    constexpr uint32_t MASK_DEST_IDX = 3;

    // Wait for matrix inside chol_cb
    tile_regs_acquire();

    unary_op_init_common(chol_cb, output_cb);
    copy_tile_to_dst_init_short(chol_cb);
    cb_wait_front(chol_cb, 1);
    copy_tile(chol_cb, 0, CHOL_DEST_IDX);

    unary_op_init_common(mask_cb, mask_cb);
    copy_tile_to_dst_init_short(mask_cb);

    cb_wait_front(mask_cb, 1);
    copy_tile(mask_cb, 0, MASK_DEST_IDX);
    cb_pop_front(mask_cb, 1);

    cb_wait_front(mask_cb, 1);
    copy_tile(mask_cb, 0, MASK_DEST_IDX + 1);
    cb_pop_front(mask_cb, 1);

    binary_op_init_common(chol_cb, mask_cb, output_cb);
    binary_bitwise_tile_init();
    bitwise_and_uint16_binary_tile(CHOL_DEST_IDX, MASK_DEST_IDX, SCRATCH_DEST_IDX);

    unary_op_init_common(chol_cb, output_cb);
    cumsum_tile_init();
    cumsum_tile(SCRATCH_DEST_IDX);

    sqrt_tile_init();
    sqrt_tile(SCRATCH_DEST_IDX);

    binary_op_init_common(chol_cb, chol_cb, output_cb);  // Unpack, Math, Pack
    div_binary_tile_init();
    div_binary_tile(CHOL_DEST_IDX, SCRATCH_DEST_IDX, SCRATCH_DEST_IDX);

    unary_op_init_common(chol_cb, chol_cb);
    transpose_wh_dest_init_short();
    transpose_wh_dest(SCRATCH_DEST_IDX);

    binary_op_init_common(chol_cb, mask_cb, output_cb);  // Unpack, Math,
    binary_bitwise_tile_init();
    bitwise_and_uint16_binary_tile(SCRATCH_DEST_IDX, MASK_DEST_IDX + 1, SCRATCH_DEST_IDX);

    tile_regs_commit();

    // ------ PACKER THREAD -------- //
    tile_regs_wait();

    cb_reserve_back(interm_cb_index, 2);
    pack_tile(SCRATCH_DEST_IDX, interm_cb_index);
    pack_tile(SCRATCH_DEST_IDX, interm_cb_index);
    cb_push_back(interm_cb_index, 2);

    tile_regs_release();

    // ------ END PACKER THREAD -------- //
    DPRINT_MATH(DPRINT << "About to transpose " << static_cast<int>(is_last) << ENDL());
    // ------------------------------------ TRANSPOSE MATH Phase -------------------------------- //
    tile_regs_acquire();
    unary_op_init_common(interm_cb_index, interm_cb_index);

    cb_wait_front(interm_cb_index, 2);
    transpose_wh_init(interm_cb_index, interm_cb_index);
    transpose_wh_tile(interm_cb_index, 0, SCRATCH_DEST_IDX);
    copy_tile_to_dst_init_short(interm_cb_index);
    copy_tile(interm_cb_index, 1, SCRATCH_DEST1_IDX);

    cb_pop_front(interm_cb_index, 2);

    tile_regs_commit();
    // ------ END MATH THREAD ------- //

    // ------ PACKER THREAD -------- //
    tile_regs_wait();

    cb_reserve_back(interm_cb_index, 2);
    pack_tile(SCRATCH_DEST_IDX, interm_cb_index);
    pack_tile(SCRATCH_DEST1_IDX, interm_cb_index);
    cb_push_back(interm_cb_index, 2);

    tile_regs_release();
    // ------ END PACKER THREAD -------- //

    // ------------------------------------ MATMUL MATH Phase ---------------------------------- //
    tile_regs_acquire();
    cb_wait_front(interm_cb_index, 2);

    mm_init(interm_cb_index, interm_cb_index, output_cb);
    matmul_tiles(interm_cb_index, interm_cb_index, 0, 1, SCRATCH_DEST_IDX, false);

    // Final Addition
    unary_op_init_common(chol_cb, output_cb);
    copy_tile_init(chol_cb);
    copy_tile(chol_cb, 0, CHOL_DEST_IDX);

    binary_op_init_common(chol_cb, interm_cb_index, interm_cb_index);  // Unpack, Math, Pack
    sub_binary_tile_init();
    sub_binary_tile(CHOL_DEST_IDX, SCRATCH_DEST_IDX, SCRATCH_DEST_IDX);

    cb_wait_front(mask_cb, 1);
    unary_op_init_common(mask_cb, mask_cb);
    copy_tile_init(mask_cb);
    copy_tile(mask_cb, 0, MASK_DEST_IDX);
    cb_pop_front(mask_cb, 1);

    binary_op_init_common(interm_cb_index, mask_cb, interm_cb_index);  // Unpack, Math,
    binary_bitwise_tile_init();
    bitwise_and_uint16_binary_tile(SCRATCH_DEST_IDX, MASK_DEST_IDX, SCRATCH_DEST_IDX);

    unary_op_init_common(interm_cb_index, interm_cb_index);
    copy_tile_init(interm_cb_index);
    copy_tile(interm_cb_index, 0, SCRATCH_DEST1_IDX);

    binary_op_init_common(interm_cb_index, interm_cb_index, interm_cb_index);  // Unpack, Math, Pack
    add_binary_tile_init();
    add_binary_tile(SCRATCH_DEST1_IDX, SCRATCH_DEST_IDX, SCRATCH_DEST_IDX);

    cb_pop_front(interm_cb_index, 2);
    cb_pop_front(chol_cb, 1);

    tile_regs_commit();
    // ------ END MATH THREAD ------- //

    // ------ PACKER THREAD -------- //
    tile_regs_wait();

    DPRINT_MATH(DPRINT << "About to push data" << static_cast<int>(is_last) << ENDL());

    if (is_last) {
        cb_reserve_back(output_cb, 1);
        pack_tile(SCRATCH_DEST_IDX, output_cb);
        cb_push_back(output_cb, 1);
    } else {
        cb_reserve_back(chol_cb, 1);
        pack_tile(SCRATCH_DEST_IDX, chol_cb);
        cb_push_back(chol_cb, 1);
    }

    tile_regs_release();
    // ------ END PACKER THREAD -------- //
}

ALWI void cholskey_loop(
    const tt::CBIndex chol_cb,
    const tt::CBIndex mask_cb,
    const tt::CBIndex output_cb,
    const tt::CBIndex interm_cb_index = tt::CBIndex::c_2) {
    constexpr uint32_t DIM = 32;
    for (size_t i = 0; i < DIM; i++) {
        const bool is_last = (i == DIM - 1);
        cholskey_subroutine(chol_cb, mask_cb, output_cb, is_last);
    }
}

namespace NAMESPACE {
/**
 * @brief Main kernel function for batched matrix multiplication (BMM).
 *
 * This function performs a blocked outer product matrix multiplication using tiles.
 * It initializes the matrix engine (FPU) and sets up circular buffers for input and output.
 * For each output tile (indexed by mt and nt), it:
 *   - Acquires the destination buffer.
 *   - Iterates over the K dimension (kt), waiting for input tiles to be available in the circular buffers.
 *   - Performs a tile-wise matrix multiplication using `matmul_tiles`.
 *   - Pops the used tiles from the input buffers.
 *   - After processing all K tiles, reserves space in the output buffer, packs the result tile, and pushes it to the
 * output buffer.
 *   - Releases the destination buffer.
 *
 * Compile-time arguments:
 *   - Mt: Number of output tile rows.
 *   - Kt: Number of tiles in the reduction dimension.
 *   - Nt: Number of output tile columns.
 *
 * Circular buffers:
 *   - cb_in0: Input buffer for matrix A tiles.
 *   - cb_in1: Input buffer for matrix B tiles.
 *   - cb_out: Output buffer for result tiles.
 *
 * Assumes that input tiles are provided in the correct order and that the reader is responsible for supplying
 * the appropriate tiles for each output tile computation.
 */

void MAIN {
    const uint32_t Mt = get_compile_time_arg_val(0);
    const uint32_t Kt = get_compile_time_arg_val(1);
    const uint32_t Nt = get_compile_time_arg_val(2);

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_3;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_mask = tt::CBIndex::c_2;

    constexpr uint32_t TILE_DIM = 32;  // Convert it to compile time arg.
    constexpr uint32_t MAT_SIZE = 10;
    constexpr uint32_t MASK_COUNT = 33;

    constexpr uint32_t LOWER_TRIANGULAR_SIZE = 16;
    const uint32_t NUM_ROWS = 4;

    cb_wait_front(cb_mask, MASK_COUNT);

    cb_wait_front(cb_inA, LOWER_TRIANGULAR_SIZE);
    for (int row = 0; row < NUM_ROWS; row++) {
        mm_init();
        tile_regs_acquire();
        for (int col = 0; col < row; col++) {
            matmul_tiles(/* ... */);
        }

        sub_tile_init();

        tile_regs_release();

        // Pack tile back
        tile_regs_wait();
        tsolve_routine();
        tile_regs_release();
    }

    cb_pop_front(cb_mask, MASK_COUNT);

    DPRINT_MATH(DPRINT << "Finished computing" << ENDL());
    // Wait for 25 Blocks and then stream each one individually.
}

}  // namespace NAMESPACE
