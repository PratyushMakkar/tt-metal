// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <random>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt-metalium/distributed.hpp>
#include <bmm_op.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "tt-metalium/core_coord.hpp"

#include <chrono>

using namespace tt::constants;
using namespace std;
using namespace tt;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

static std::string name = "TSOLVE_MULTI_TILE";

float compute_relative_error(std::vector<bfloat16> golden_vec, std::vector<bfloat16> result_vec, size_t MAX_COUNT) {
    float max_dev(0.0f);
    for (size_t id = 0; id < golden_vec.size() && id < MAX_COUNT; id++) {
        float dev = float(result_vec[id]) - float(golden_vec[id]);
        float relative_error = std::abs(dev) / static_cast<float>(golden_vec[id]);
        max_dev = std::max(max_dev, relative_error);
    }
    return max_dev;
}

template <typename T>
inline void push_back_tile(std::vector<T>& src_vec, const std::vector<T>& untiled_data) {
    src_vec.insert(src_vec.end(), untiled_data.begin(), untiled_data.end());
}

// Multi-tile triangular solve on device.
// Solves Lx = b where L is a NUM_ROWS×NUM_ROWS block lower triangular matrix (each block 32×32).
//
// DRAM layout for src0: [NUM_A_TILES A tiles | 1 unit tile | NUM_B_TILES B tiles]
// DRAM layout for src1: [MASK_COUNT mask tiles]
//
// Circular buffer mapping (must match compute kernel):
//   c_0: CB_MATRIX_A       - Lower triangular A tiles (LOWER_TRIANGULAR_SIZE tiles)
//   c_1: CB_VECTOR_B       - RHS vector B tiles (NUM_ROWS tiles)
//   c_2: CB_SOLUTION_VEC   - Output solution vector (NUM_ROWS tiles)
//   c_3: CB_INTERM_SOLUTION_VEC - Growing intermediate solution (5 tiles)
//   c_4: CB_INTERM_TSOLVE_RHS  - Tsolve routine working buffer (3 tiles)
//   c_5: CB_MASK            - Masks for single-tile tsolve (MASK_COUNT tiles, UInt16)
//   c_6: CB_UNIT_TILE       - Tile of all 1.0 (1 tile)
//   c_7: CB_INTERM          - Tsolve routine intermediates (3 tiles)
void tsolve_single_core(
    const std::vector<bfloat16>& a,
    const std::vector<bfloat16>& masks,
    std::vector<bfloat16>& output,
    uint32_t NUM_ROWS,
    uint32_t NUM_A_TILES,
    uint32_t NUM_B_TILES,
    uint32_t NUM_MASKS,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    Program program{};
    CoreCoord core({0, 0});

    uint32_t single_tile_size = sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;
    tt::DataFormat cb_data_format = tt::DataFormat::Float16_b;
    tt::DataFormat cb_mask_format = tt::DataFormat::Float16_b;
    MathFidelity math_fidelity = MathFidelity::HiFi4;

    // DRAM buffers
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = single_tile_size, .buffer_type = tt_metal::BufferType::DRAM};

    distributed::ReplicatedBufferConfig buffer_config_A{.size = sizeof(bfloat16) * a.size()};
    distributed::ReplicatedBufferConfig buffer_config_masks{.size = sizeof(bfloat16) * masks.size()};
    distributed::ReplicatedBufferConfig buffer_config_out{.size = NUM_ROWS * single_tile_size};

    auto src0_dram_buffer = distributed::MeshBuffer::create(buffer_config_A, dram_config, mesh_device.get());
    auto src1_dram_buffer = distributed::MeshBuffer::create(buffer_config_masks, dram_config, mesh_device.get());
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config_out, dram_config, mesh_device.get());

    // ---- Circular Buffers ----
    // c_0: CB_MATRIX_A — lower triangular A tiles
    uint32_t cb0_index = CBIndex::c_0;
    CircularBufferConfig cb0_config =
        CircularBufferConfig(NUM_A_TILES * single_tile_size, {{cb0_index, cb_data_format}})
            .set_page_size(cb0_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb0_config);

    // c_1: CB_VECTOR_B — RHS vector B tiles
    uint32_t cb1_index = CBIndex::c_1;
    CircularBufferConfig cb1_config =
        CircularBufferConfig(NUM_B_TILES * single_tile_size, {{cb1_index, cb_data_format}})
            .set_page_size(cb1_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb1_config);

    // c_2: CB_SOLUTION_VEC — output solution vector
    uint32_t cb2_index = CBIndex::c_2;
    CircularBufferConfig cb2_config = CircularBufferConfig(NUM_ROWS * single_tile_size, {{cb2_index, cb_data_format}})
                                          .set_page_size(cb2_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb2_config);

    // c_3: CB_INTERM_SOLUTION_VEC — growing intermediate solution
    // Needs to hold old solutions (read side) + new solutions (write side) simultaneously.
    // Max simultaneous usage: row=2 needs 2 old + 3 new = 5 tiles.
    uint32_t cb3_index = CBIndex::c_3;
    uint32_t cb3_num_tiles = 5;
    CircularBufferConfig cb3_config =
        CircularBufferConfig(cb3_num_tiles * single_tile_size, {{cb3_index, cb_data_format}})
            .set_page_size(cb3_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb3_config);

    // c_4: CB_INTERM_TSOLVE_RHS — tsolve routine working buffer (in: B tile, out: X solution)
    uint32_t cb4_index = CBIndex::c_4;
    CircularBufferConfig cb4_config = CircularBufferConfig(3 * single_tile_size, {{cb4_index, cb_data_format}})
                                          .set_page_size(cb4_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb4_config);

    // c_5: CB_MASK — masks for single-tile tsolve routine (UInt16)
    uint32_t cb5_index = CBIndex::c_5;
    CircularBufferConfig cb5_config = CircularBufferConfig(NUM_MASKS * single_tile_size, {{cb5_index, cb_mask_format}})
                                          .set_page_size(cb5_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb5_config);

    // c_6: CB_UNIT_TILE — tile of all 1.0
    uint32_t cb6_index = CBIndex::c_6;
    CircularBufferConfig cb6_config = CircularBufferConfig(1 * single_tile_size, {{cb6_index, cb_data_format}})
                                          .set_page_size(cb6_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb6_config);

    // c_7: CB_INTERM — tsolve routine intermediates
    uint32_t cb7_index = CBIndex::c_7;
    CircularBufferConfig cb7_config = CircularBufferConfig(3 * single_tile_size, {{cb7_index, cb_data_format}})
                                          .set_page_size(cb7_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb7_config);

    // ---- Kernels ----
    // Reader kernel
    std::vector<uint32_t> reader_compile_time_args;
    TensorAccessorArgs(*src0_dram_buffer).append_to(reader_compile_time_args);
    TensorAccessorArgs(*src1_dram_buffer).append_to(reader_compile_time_args);
    auto reader_id = tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "/matmul/tsolve_multi_tile/kernels/dataflow/reader_single_core_mm.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_compile_time_args});

    // Writer kernel (local copy, reads from c_2)
    std::vector<uint32_t> writer_compile_time_args;
    TensorAccessorArgs(*dst_dram_buffer).append_to(writer_compile_time_args);
    auto writer_id = tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "/matmul/tsolve_multi_tile/kernels/dataflow/writer_single_core_mm.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_compile_time_args});

    // Compute kernel
    std::vector<uint32_t> compute_compile_time_args = {NUM_ROWS, NUM_A_TILES, NUM_MASKS};
    tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "/matmul/tsolve_multi_tile/kernels/compute/tsolve_multi_tile.cpp",
        core,
        tt_metal::ComputeConfig{.math_fidelity = math_fidelity, .compile_args = compute_compile_time_args});

    // Runtime arguments
    uint32_t src0_addr = src0_dram_buffer->address();
    uint32_t src1_addr = src1_dram_buffer->address();
    uint32_t dst_addr = dst_dram_buffer->address();
    // Reader: {src0_addr, src1_addr, NUM_A_TILES, NUM_B_TILES, NUM_MASKS, NUM_VECTORS=1}
    tt_metal::SetRuntimeArgs(program, reader_id, core, {src0_addr, src1_addr, NUM_A_TILES, NUM_B_TILES, NUM_MASKS, 1U});
    // Writer: {dst_addr, Mt=NUM_ROWS, Nt=1}
    tt_metal::SetRuntimeArgs(program, writer_id, core, {dst_addr, NUM_ROWS, 1U});

    // Execute
    auto start = std::chrono::high_resolution_clock::now();

    distributed::EnqueueWriteMeshBuffer(cq, src0_dram_buffer, a, false);
    distributed::EnqueueWriteMeshBuffer(cq, src1_dram_buffer, masks, false);
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::EnqueueReadMeshBuffer(cq, output, dst_dram_buffer, true);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    fmt::print("Solved in {:.2f} ms\n", duration.count());
}

int main() {
    bool pass = true;

    try {
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // Multi-tile triangular solve parameters
        // L is a NUM_ROWS×NUM_ROWS block lower triangular matrix (each block is 32×32)
        constexpr uint32_t NUM_ROWS = 4;
        constexpr uint32_t LOWER_TRIANGULAR_SIZE = NUM_ROWS * (NUM_ROWS + 1) / 2;  // 10
        constexpr uint32_t LOOP_COUNT = 32U;
        constexpr uint32_t MASK_COUNT = LOOP_COUNT + 1U;       // 33
        constexpr uint32_t FULL_DIM = NUM_ROWS * TILE_HEIGHT;  // 128

        // Build the full 128×128 lower triangular matrix L in row-major
        // Diagonal blocks: 2.0 on the 32×32 diagonal
        // Off-diagonal blocks: 0.5 on the block diagonal (element [k,k] for k=0..31)
        std::vector<float> L_full(FULL_DIM * FULL_DIM, 0.0f);
        for (uint32_t block_row = 0; block_row < NUM_ROWS; block_row++) {
            for (uint32_t block_col = 0; block_col <= block_row; block_col++) {
                for (uint32_t i = 0; i < TILE_HEIGHT; i++) {
                    uint32_t global_i = block_row * TILE_HEIGHT + i;
                    if (block_row == block_col) {
                        // Diagonal block: 2.0 on diagonal
                        L_full[global_i * FULL_DIM + (block_col * TILE_WIDTH + i)] = 4.0f;
                    } else {
                        // Off-diagonal block: 0.5 on block diagonal
                        L_full[global_i * FULL_DIM + (block_col * TILE_WIDTH + i)] = 1.0f;
                    }
                }
            }
        }

        // Expected solution: X = all ones (128×32)
        std::vector<float> X_full(FULL_DIM * TILE_WIDTH, 1.0f);

        // Compute B = L * X (128×32)
        std::vector<float> B_full(FULL_DIM * TILE_WIDTH, 0.0f);
        for (uint32_t i = 0; i < FULL_DIM; i++) {
            for (uint32_t j = 0; j < TILE_WIDTH; j++) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < FULL_DIM; k++) {
                    sum += L_full[i * FULL_DIM + k] * X_full[k * TILE_WIDTH + j];
                }
                B_full[i * TILE_WIDTH + j] = sum;
            }
        }

        // ---- Pack src0: [10 A tiles | 1 unit tile | 4 B tiles] ----
        std::vector<bfloat16> src0_vec;

        // Pack A tiles in lower triangular order
        for (uint32_t block_row = 0; block_row < NUM_ROWS; block_row++) {
            for (uint32_t block_col = 0; block_col <= block_row; block_col++) {
                std::vector<bfloat16> tile(TILE_HEIGHT * TILE_WIDTH, bfloat16(0.0f));
                for (uint32_t i = 0; i < TILE_HEIGHT; i++) {
                    for (uint32_t j = 0; j < TILE_WIDTH; j++) {
                        uint32_t global_i = block_row * TILE_HEIGHT + i;
                        uint32_t global_j = block_col * TILE_WIDTH + j;
                        tile[i * TILE_WIDTH + j] = bfloat16(L_full[global_i * FULL_DIM + global_j]);
                    }
                }
                push_back_tile(src0_vec, tile);
            }
        }
        assert(src0_vec.size() == LOWER_TRIANGULAR_SIZE * TILE_HEIGHT * TILE_WIDTH);

        // Pack unit tile (all 1.0)
        std::vector<bfloat16> unit_tile(TILE_HEIGHT * TILE_WIDTH, bfloat16(1.0f));
        push_back_tile(src0_vec, unit_tile);

        // Pack B tiles (4 tiles, one per block row)
        for (uint32_t block_row = 0; block_row < NUM_ROWS; block_row++) {
            std::vector<bfloat16> tile(TILE_HEIGHT * TILE_WIDTH, bfloat16(0.0f));
            for (uint32_t i = 0; i < TILE_HEIGHT; i++) {
                for (uint32_t j = 0; j < TILE_WIDTH; j++) {
                    uint32_t global_i = block_row * TILE_HEIGHT + i;
                    tile[i * TILE_WIDTH + j] = bfloat16(B_full[global_i * TILE_WIDTH + j]);
                }
            }
            push_back_tile(src0_vec, tile);
        }

        uint32_t total_src0_tiles = LOWER_TRIANGULAR_SIZE + 1 + NUM_ROWS;  // 15
        assert(src0_vec.size() == total_src0_tiles * TILE_HEIGHT * TILE_WIDTH);

        // Tilize src0
        src0_vec = tilize_nfaces(src0_vec, total_src0_tiles * TILE_HEIGHT, TILE_WIDTH);

        // ---- Pack src1: [33 mask tiles] ----
        std::vector<bfloat16> src1_vec;

        // Mask 0: diagonal mask (1s on diagonal)
        src1_vec.resize(TILE_WIDTH * TILE_HEIGHT, bfloat16(0.0f));
        for (size_t idx = 0; idx < 32; idx++) {
            src1_vec[idx + TILE_WIDTH * idx] = bfloat16(1.0f);
        }

        // Masks 1-32: column masks (1s in a single column, spanning all rows)
        for (size_t i = 0; i < LOOP_COUNT; i++) {
            size_t start_idx = i * TILE_WIDTH;
            std::vector<bfloat16> col_mask(TILE_HEIGHT * TILE_WIDTH, bfloat16(0.0f));
            for (size_t idx = start_idx; idx < start_idx + TILE_WIDTH; idx++) {
                col_mask[idx] = bfloat16(1.0f);
            }
            push_back_tile(src1_vec, col_mask);
        }

        assert(src1_vec.size() == MASK_COUNT * TILE_WIDTH * TILE_HEIGHT);
        src1_vec = tilize_nfaces(src1_vec, MASK_COUNT * TILE_HEIGHT, TILE_WIDTH);

        // ---- Execute ----
        std::vector<bfloat16> result_vec(NUM_ROWS * TILE_HEIGHT * TILE_WIDTH);

        auto start = std::chrono::high_resolution_clock::now();
        tsolve_single_core(
            src0_vec, src1_vec, result_vec, NUM_ROWS, LOWER_TRIANGULAR_SIZE, NUM_ROWS, MASK_COUNT, mesh_device);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end - start;
        fmt::print("Total time: {:.2f} ms\n", duration.count());

        // ---- Print first tile (raw, before untilize) ----
        {
            fmt::print("=== First received tile (untilized) ===\n");
            std::vector<bfloat16> first_tile_raw(
                result_vec.begin() + 2 * TILE_HEIGHT * TILE_WIDTH, result_vec.begin() + 3 * TILE_HEIGHT * TILE_WIDTH);
            auto first_tile = untilize_nfaces(first_tile_raw, TILE_HEIGHT, TILE_WIDTH);
            for (uint32_t r = 0; r < TILE_HEIGHT; r++) {
                for (uint32_t c = 0; c < TILE_WIDTH; c++) {
                    fmt::print("{:8.4f} ", static_cast<float>(first_tile[r * TILE_WIDTH + c]));
                }
                fmt::print("\n");
            }
            fmt::print("=======================================\n");
        }

        // ---- Validate ----
        // Untilize output: NUM_ROWS tiles → (NUM_ROWS*32) × 32
        result_vec = untilize_nfaces(result_vec, NUM_ROWS * TILE_HEIGHT, TILE_WIDTH);

        // Expected solution: all ones
        std::vector<bfloat16> X_expected(TILE_HEIGHT * TILE_WIDTH, bfloat16(1.0f));

        float worst_dev = 0.0f;
        for (size_t tile_idx = 0; tile_idx < NUM_ROWS; tile_idx++) {
            size_t offset = tile_idx * TILE_HEIGHT * TILE_WIDTH;
            std::vector<bfloat16> single_result(
                result_vec.begin() + offset, result_vec.begin() + offset + TILE_HEIGHT * TILE_WIDTH);
            float max_dev = compute_relative_error(X_expected, single_result, TILE_HEIGHT * TILE_WIDTH);
            worst_dev = std::max(worst_dev, max_dev);
            if (max_dev >= 0.1) {
                fmt::print("Tile {} FAILED -- max relative error = {}\n", tile_idx, max_dev);
            }
        }
        fmt::print("Worst max relative error across {} output tiles: {}\n", NUM_ROWS, worst_dev);
        TT_FATAL(worst_dev < 0.1, "Deviation is too high. Worst deviation: {}, Threshold: 0.1", worst_dev);

        pass &= mesh_device->close();

    } catch (const std::exception& e) {
        fmt::print(stderr, "Test failed with exception!\n");
        fmt::print(stderr, "{}\n", e.what());
        throw;
    }

    if (pass) {
        fmt::print("Test Passed\n");
    } else {
        TT_THROW("Test Failed");
    }

    TT_ASSERT(pass);

    return 0;
}
