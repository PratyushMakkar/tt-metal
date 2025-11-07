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

ALWI void cholskey_subroutine(
    const tt::CBIndex chol_cb, 
    const tt::CBIndex mask_cb, 
    const tt::CBIndex output_cb, 
    const tt::CBIndex interm_cb_index,
    const bool is_last
);

ALWI void cholskey(const tt::CBIndex chol_cb, const tt::CBIndex mask_cb, const tt::CBIndex output_cb);

ALWI void cholskey(const tt::CBIndex chol_cb, const tt::CBIndex mask_cb, const tt::CBIndex output_cb) {
    constexpr uint32_t DIM = 32;
    for (uint32_t i = 0; i < DIM - 1; ++i) {
        //cholskey_subroutine(chol_cb, mask_cb, output_cb);
    }
    //cholskey_subroutine(chol_cb, mask_cb, output_cb, true);
}

ALWI void cholskey_subroutine (
    const tt::CBIndex chol_cb, 
    const tt::CBIndex mask_cb, 
    const tt::CBIndex output_cb, 
    const bool is_last = false,
    const tt::CBIndex interm_cb_index = tt::CBIndex::c_2
) {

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

    DPRINT_MATH(DPRINT << "Pushed data" << static_cast<int>(is_last) << ENDL());
    tile_regs_release();
// ------ END PACKER THREAD -------- //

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

    constexpr tt::CBIndex cb_in0 = tt::CBIndex::c_0;
    constexpr tt::CBIndex cb_in1 = tt::CBIndex::c_1;
    constexpr tt::CBIndex cb_out = tt::CBIndex::c_16;
    constexpr tt::CBIndex cb_chol = tt::CBIndex::c_3;

    constexpr uint32_t DIM = 32;

    tile_regs_acquire();
    unary_op_init_common(cb_in0, cb_chol);
    copy_tile_to_dst_init_short(cb_in0);
    cb_wait_front(cb_in0, 1);
    copy_tile(cb_in0, 0, 0);
    tile_regs_commit();

    tile_regs_wait();

    cb_reserve_back(cb_chol, 1);
    pack_tile(0, cb_chol);
    cb_push_back(cb_chol, 1);

    tile_regs_release();

    cholskey_subroutine(cb_chol, cb_in1, cb_out, false);
    cholskey_subroutine(cb_chol, cb_in1, cb_out, false);
    cholskey_subroutine(cb_chol, cb_in1, cb_out, false);
    cholskey_subroutine(cb_chol, cb_in1, cb_out, true);

    //cholskey_subroutine(cb_chol, cb_in1, cb_out, true);
    //cholskey_subroutine(cb_in0, cb_in1, cb_out, true);
    //cholskey_matmul(cb_out, cb_in1, cb_out);
}

}  // namespace NAMESPACE
