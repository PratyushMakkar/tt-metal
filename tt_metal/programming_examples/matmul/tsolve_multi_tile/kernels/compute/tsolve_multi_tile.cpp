// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/cumsum.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/transpose_wh_dest.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/reshuffle.h"
#include "hostdevcommon/kernel_structs.h"

#include "api/compute/cb_api.h"

using std::uint32_t;

/**
 * Inputs:
 * CB_MATRIX_A : The larger A matrix, we also provide an idx to read from.
 * CB_MASK : A collection of masks.
 * CB_TILE_B : The B tile. (Modify in place.)
 * CB_INTERM : A buffer for intermediate data.
 *
 */
int CB_SOLUTION_VEC = 2;

ALWI void tsolve_routine(
    const tt::CBIndex CB_MATRIX_A,
    const uint8_t CB_A_TILE_IDX,

    const tt::CBIndex CB_TILE_B,
    const uint8_t CB_TILE_B_IDX,

    const tt::CBIndex CB_MASK,

    const tt::CBIndex CB_UNIT_TILE,  // We just need the tile of all 1s
    const tt::CBIndex CB_INTERM) {
    constexpr uint32_t DIM = 32;

    static int cnt = 0;  // DEBUG
    cnt++;
    // ------------------------------------ MATH Phase -------------------------------- //
    tile_regs_acquire();

    // Wait for matrices A(0)/B(1)
    /*
        Here we just get a mask for the diagonal elements so that I can use it to normalize the columns.
    */
    unary_op_init_common(CB_MASK, CB_MASK);
    copy_tile_init(CB_MASK);
    copy_tile(CB_MASK, 0, 0);

    unary_op_init_common(CB_MATRIX_A, CB_MATRIX_A);
    copy_tile_init(CB_MATRIX_A);
    copy_tile(CB_MATRIX_A, CB_A_TILE_IDX, 1);

    /*
        Here I actually perform the mask.
    */
    // binary_op_init_common(CB_MASK, CB_MATRIX_A, CB_INTERM);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);

    // cb_wait_front(CB_TILE_B, 1);
    // unary_op_init_common(CB_TILE_B, CB_TILE_B);
    // copy_tile_init(CB_TILE_B);
    // copy_tile(CB_TILE_B, 0, 2);

    tile_regs_commit();
    // ------------------------------------ END MATH Phase -------------------------------- //

    // ------ PACKER THREAD -------- //
    tile_regs_wait();

    /*
    Pack everything back, pack a 0 tile (since acquire tile clears dest regsiters.)
    */
    cb_reserve_back(CB_INTERM, 3);
    pack_tile(0, CB_INTERM);  // Pack diagonal masked
    pack_tile(1, CB_INTERM);  // Pack A
    pack_tile(2, CB_INTERM);
    cb_push_back(CB_INTERM, 3);

    tile_regs_release();
    // ------ END PACKER THREAD -------- //

    // ------------------------------------ MATH Phase -------------------------------- //
    tile_regs_acquire();

    cb_wait_front(CB_INTERM, 3);

    // Creating divisor where the all elements are the diagonal
    /*
     * Multiply with a tile of literall all 1s so that each row is that diagonal element.
     */
    mm_init(CB_INTERM, CB_UNIT_TILE, CB_TILE_B);
    matmul_tiles(CB_INTERM, CB_UNIT_TILE, 0, 0, 0);
    // cb_pop_front(CB_UNIT_TILE, 1);

    /*
    Get the A tile back.
    */
    // Creating A within Ax=B
    unary_op_init_common(CB_INTERM, CB_INTERM);
    copy_tile_init(CB_INTERM);
    copy_tile(CB_INTERM, 1, 1);

    /*
        Normalize the A tile by the elemnts of the diagonal.
    */
    // binary_op_init_common(CB_INTERM, CB_INTERM, CB_INTERM);
    div_binary_tile_init();
    div_binary_tile(1, 0, 1);

    // Creating B within Ax=B
    cb_wait_front(CB_TILE_B, 1);
    unary_op_init_common(CB_TILE_B, CB_TILE_B);
    copy_tile_init(CB_TILE_B);
    copy_tile(CB_TILE_B, CB_TILE_B_IDX, 2);

    /*
        Normalize the B tile by the elemnts of the diagonal of tile A.
    */
    // binary_op_init_common(CB_TILE_B, CB_INTERM, CB_INTERM);
    div_binary_tile_init();
    div_binary_tile(2, 0, 2);
    cb_pop_front(CB_TILE_B, 1);

    cb_pop_front(CB_INTERM, 3);
    tile_regs_commit();
    // // ------------------------------------ END MATH Phase -------------------------------- //

    // // ------ PACKER THREAD -------- //
    tile_regs_wait();

    cb_reserve_back(CB_INTERM, 3);
    pack_tile(1, CB_INTERM);  // Pack A [0]
    pack_tile(2, CB_INTERM);  // Pack B [1]
    pack_tile(3, CB_INTERM);  // Pack X (currently 0) [2]
    cb_push_back(CB_INTERM, 3);

    tile_regs_release();
    // // ------ END PACKER THREAD -------- //

    // We now have the final loop. We perform Ax and then do B - Ax, followed by a mask.
    const size_t LOOP_COUNT = 32;
    for (size_t i = 0; i < LOOP_COUNT; i++) {
        // ------------------------------------ MATH Phase -------------------------------- //
        tile_regs_acquire();

        cb_wait_front(CB_INTERM, 3);

        // Perform Ax
        mm_init(CB_INTERM, CB_INTERM, CB_INTERM);
        matmul_tiles(CB_INTERM, CB_INTERM, 0, 2, 0);

        // Bring in B
        unary_op_init_common(CB_INTERM, CB_INTERM);
        copy_tile_init(CB_INTERM);
        copy_tile(CB_INTERM, 1, 1);

        // Perform B-Ax
        // binary_op_init_common(CB_INTERM, CB_INTERM, CB_INTERM);
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 2);

        // Copy the mask
        unary_op_init_common(CB_MASK, CB_MASK);
        copy_tile_init(CB_MASK);
        copy_tile(CB_MASK, i + 1, 3);

        // Store the obtained column in 2
        // binary_op_init_common(CB_MASK, CB_INTERM, CB_INTERM);
        mul_binary_tile_init();
        mul_binary_tile(3, 2, 2);

        // Bring in X
        unary_op_init_common(CB_INTERM, CB_INTERM);
        copy_tile_init(CB_INTERM);
        copy_tile(CB_INTERM, 2, 3);

        // binary_op_init_common(CB_INTERM, CB_INTERM, CB_INTERM);
        add_binary_tile_init();
        add_binary_tile(3, 2, 2);

        unary_op_init_common(CB_INTERM, CB_INTERM);
        copy_tile_init(CB_INTERM);
        copy_tile(CB_INTERM, 0, 0);

        cb_pop_front(CB_INTERM, 3);

        tile_regs_commit();
        // ------------------------------------ END MATH Phase -------------------------------- //
        tile_regs_wait();

        cb_reserve_back(CB_INTERM, 3);
        pack_tile(0, CB_INTERM);  // Pack A
        pack_tile(1, CB_INTERM);  // Pack B
        pack_tile(2, CB_INTERM);  // Pack X
        cb_push_back(CB_INTERM, 3);

        if (i == LOOP_COUNT - 1) {
            cb_reserve_back(CB_TILE_B, 1);
            pack_tile(2, CB_TILE_B);
            cb_push_back(CB_TILE_B, 1);
        }
        tile_regs_release();
    }

    // Pop the leftover [A_norm, B_norm, X] from CB_INTERM before next vector
    cb_wait_front(CB_INTERM, 3);
    cb_pop_front(CB_INTERM, 3);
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
    constexpr uint32_t MASK_COUNT = 33;

    constexpr uint32_t LOWER_TRIANGULAR_SIZE = 36;
    constexpr uint32_t NUM_ROWS = 8;

    constexpr tt::CBIndex CB_MATRIX_A = tt::CBIndex::c_0;
    constexpr tt::CBIndex CB_VECTOR_B = tt::CBIndex::c_1;
    constexpr tt::CBIndex CB_SOLUTION_VEC = tt::CBIndex::c_2;

    constexpr tt::CBIndex CB_INTERM_SOLUTION_VEC = tt::CBIndex::c_3;
    constexpr tt::CBIndex CB_INTERM_TSOLVE_RHS = tt::CBIndex::c_4;  // Tsolve routine (in : B tile, out: X solution )

    constexpr tt::CBIndex CB_MASK = tt::CBIndex::c_5;       // Masks for Tsolve routine
    constexpr tt::CBIndex CB_UNIT_TILE = tt::CBIndex::c_6;  // A tile of unit elements
    constexpr tt::CBIndex CB_INTERM = tt::CBIndex::c_7;     // Tsolve routine intermediates

    constexpr uint32_t ACCUM_DEST_IDX = 0;
    constexpr uint32_t TSOLVE_RHS_DEST_IDX = 1;

    cb_wait_front(CB_MASK, MASK_COUNT);
    cb_wait_front(CB_MATRIX_A, LOWER_TRIANGULAR_SIZE);
    cb_wait_front(CB_VECTOR_B, NUM_ROWS);

    cb_wait_front(CB_UNIT_TILE, 1U);

    tile_regs_acquire();
    tile_regs_commit();

    tile_regs_wait();
    cb_reserve_back(CB_INTERM_SOLUTION_VEC, NUM_ROWS);
    for (uint8_t idx = 0; idx < NUM_ROWS; idx++) {
        pack_tile(0, CB_INTERM_SOLUTION_VEC);
    }
    cb_push_back(CB_INTERM_SOLUTION_VEC, NUM_ROWS);
    tile_regs_release();

    uint32_t matrix_a_tile_idx = 0;
    for (uint8_t row = 0; row < NUM_ROWS; row++) {
        cb_wait_front(CB_INTERM_SOLUTION_VEC, NUM_ROWS);

        tile_regs_acquire();

        if (row > 0) {
            mm_init(CB_MATRIX_A, CB_INTERM_SOLUTION_VEC, CB_INTERM_SOLUTION_VEC);
            // Clear the tiles
            for (int col = 0; col < row; col++) {
                matmul_tiles(
                    CB_MATRIX_A, CB_INTERM_SOLUTION_VEC, matrix_a_tile_idx, col, ACCUM_DEST_IDX /* ACCUM MODE */);
                matrix_a_tile_idx++;
            }
        }

        // Copy the tile into a register
        unary_op_init_common(CB_VECTOR_B, CB_VECTOR_B);
        copy_tile_init(CB_VECTOR_B);
        copy_tile(CB_VECTOR_B, row, TSOLVE_RHS_DEST_IDX);

        if (row > 0) {
            sub_binary_tile_init();
            sub_binary_tile(TSOLVE_RHS_DEST_IDX, ACCUM_DEST_IDX, TSOLVE_RHS_DEST_IDX);
        }

        tile_regs_commit();

        // Pack B
        tile_regs_wait();

        // Test probe
        cb_reserve_back(CB_INTERM_TSOLVE_RHS, 1);
        pack_tile(TSOLVE_RHS_DEST_IDX, CB_INTERM_TSOLVE_RHS);
        cb_push_back(CB_INTERM_TSOLVE_RHS, 1);
        tile_regs_release();

        // Pack tile back
        // TODO : Refactor tsolve routine. Expects tile back in CB_INTERM_TSOLVE_RHS.
        tsolve_routine(CB_MATRIX_A, matrix_a_tile_idx, CB_INTERM_TSOLVE_RHS, 0, CB_MASK, CB_UNIT_TILE, CB_INTERM);
        matrix_a_tile_idx++;

        tt::CBIndex writeback_buffer = (row == (NUM_ROWS - 1)) ? CB_SOLUTION_VEC : CB_INTERM_SOLUTION_VEC;
        // Writeback to growing solution vector
        // NOTE: Do NOT pop CB_INTERM_SOLUTION_VEC yet — we still need to read old solutions from it.
        cb_reserve_back(writeback_buffer, NUM_ROWS);

        // Copy previous solutions from CB_INTERM_SOLUTION_VEC (read side) to writeback_buffer (write side)
        for (uint8_t idx = 0; idx < row; idx++) {
            tile_regs_acquire();
            unary_op_init_common(CB_INTERM_SOLUTION_VEC, CB_INTERM_SOLUTION_VEC);
            copy_tile_init(CB_INTERM_SOLUTION_VEC);
            copy_tile(CB_INTERM_SOLUTION_VEC, idx, TSOLVE_RHS_DEST_IDX);
            tile_regs_commit();

            tile_regs_wait();
            pack_tile(TSOLVE_RHS_DEST_IDX, writeback_buffer);
            tile_regs_release();
        }

        // Copy new solution from tsolve routine
        tile_regs_acquire();
        cb_wait_front(CB_INTERM_TSOLVE_RHS, 1);
        unary_op_init_common(CB_INTERM_TSOLVE_RHS, CB_INTERM_TSOLVE_RHS);
        copy_tile_init(CB_INTERM_TSOLVE_RHS);
        copy_tile(CB_INTERM_TSOLVE_RHS, 0, TSOLVE_RHS_DEST_IDX);
        cb_pop_front(CB_INTERM_TSOLVE_RHS, 1);
        tile_regs_commit();

        tile_regs_wait();
        for (uint8_t idx = row; idx < NUM_ROWS; idx++) {
            pack_tile(TSOLVE_RHS_DEST_IDX, writeback_buffer);
        }
        tile_regs_release();

        cb_push_back(writeback_buffer, NUM_ROWS);
        cb_pop_front(CB_INTERM_SOLUTION_VEC, NUM_ROWS);

        // We pop the old solutions as we read them out — they have been copied to writeback_buffer
    }

    cb_pop_front(CB_UNIT_TILE, 1U);
    cb_pop_front(CB_MATRIX_A, LOWER_TRIANGULAR_SIZE);
    cb_pop_front(CB_VECTOR_B, NUM_ROWS);
    cb_pop_front(CB_MASK, MASK_COUNT);
}

}  // namespace NAMESPACE
