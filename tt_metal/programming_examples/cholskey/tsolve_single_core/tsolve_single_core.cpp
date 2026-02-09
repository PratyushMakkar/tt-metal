// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <random>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/util.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt-metalium/command_queue.hpp>
#include <tt-metalium/distributed.hpp>
#include <bmm_op.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "tt-metalium/core_coord.hpp"

using namespace tt::constants;
using namespace std;
using namespace tt;
using namespace tt::tt_metal;

// Reference implementation of matrix multiplication.
// Array A is of size MxK, Array B is of size KxN, and the output C is of size MxN.
// The implementation is bare bones and does not include optimizations such as tiling or vectorization.
// This is intended to be used as a golden reference for testing the Metalium implementation.
#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

#define TSOLVE_DEBUG 0

static std::string name = "CHOLSKEY";

template<typename T> 
void pretty_print_mat(const std::vector<std::vector<T>>& mat, const std::string name);

template<typename T> 
std::vector<std::vector<T>> matmul_diag (const std::vector<std::vector<T>>& matA, const std::vector<std::vector<T>>& matB);

template<typename T> 
std::vector<std::vector<T>> matmul_triangular_solve (std::vector<std::vector<T>> A, std::vector<std::vector<T>> B);

float compute_relative_error (
    std::vector<bfloat16> golden_vec, 
    std::vector<bfloat16> result_vec,
    size_t MAX_COUNT
) 
{
    float max_dev(0.0f);
    for (size_t id = 0; id < golden_vec.size() && id < MAX_COUNT; id++) {
        float dev = static_cast<float>(result_vec[id]) - static_cast<float>(golden_vec[id]);
        float relative_error = std::abs(dev)/static_cast<float>(golden_vec[id]);
        max_dev = std::max(max_dev, relative_error);
    }
    return max_dev;
}

template<typename T> 
inline void push_back_tile(std::vector<T> &src_vec, const std::vector<T> &untiled_data) {
    src_vec.insert(src_vec.end(), untiled_data.begin(), untiled_data.end());
}

// Matrix multiplication using the accelerator.
// Input a and b as well as output are vectors of bfloat16. But in the tiled layout.
// The input a is of size MxK, input b is of size KxN, and the output c is of size MxN.
// For this function, M, N and N must be divisible by TILE_HEIGHT and TILE_WIDTH respectively as that is the native unit
// of computation on the accelerator.
void cholesky_single_core (
    const std::vector<bfloat16>& a,
    const std::vector<uint16_t>& b,
    std::vector<bfloat16>& output,
    bool bcast_batch,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t NUM_MASKS,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) 
{
    // Set up mesh command queue, workload, device range, and program. This is a single-core example using core {0,0}.
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    Program program{};
    // Core range from x: [0, 0] to y: [0, 0] (single core at {0, 0})
    CoreCoord core({0, 0});

    // Calcaulate the number of tiles for each dimension.
    uint32_t Mt = M / TILE_HEIGHT;
    uint32_t Kt = K / TILE_WIDTH;
    uint32_t Nt = N / TILE_WIDTH;

    // Create DRAM buffers for the input and output data.
    uint32_t single_tile_size = sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;
    uint32_t single_tile_mask_size = sizeof(uint16_t) * TILE_HEIGHT * TILE_WIDTH;

    assert(single_tile_mask_size == single_tile_size);
    // We allocate DRAM buffers for the input and output data (replicated per device across the mesh).
    // Setting page_size to single_tile_size is the most common configuration for memory buffers in Metalium
    // as it is generic, works for most cases and achieves good performance.
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = single_tile_size, .buffer_type = tt_metal::BufferType::DRAM};

    distributed::ReplicatedBufferConfig buffer_config_A{.size = sizeof(bfloat16) * a.size()};
    distributed::ReplicatedBufferConfig buffer_config_B{.size = sizeof(uint16_t) * b.size()};
    distributed::ReplicatedBufferConfig buffer_config_C{.size = sizeof(bfloat16) * output.size()};

    auto src0_dram_buffer = distributed::MeshBuffer::create(buffer_config_A, dram_config, mesh_device.get());
    auto src1_dram_buffer = distributed::MeshBuffer::create(buffer_config_B, dram_config, mesh_device.get());
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config_C, dram_config, mesh_device.get());

    // Create circular buffers for the input and output data.
    // Using 2 tiles per circular buffer to allow for double buffering (data movement can be reading from one tile while
    // the compute kernel is using the other tile). This number can be adjusted based on the use case. But geberally
    // diminishing returns observed after several tiles.
    tt::DataFormat cb_data_format = tt::DataFormat::Float16_b;
    tt::DataFormat cb1_data_format = tt::DataFormat::UInt16;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    uint32_t src0_cb_index = CBIndex::c_0;
    uint32_t num_input_tiles = 6;
    uint32_t num_interm_tiles = 2;
    CircularBufferConfig cb_src0_config =
        CircularBufferConfig(num_input_tiles * single_tile_size, {{src0_cb_index, cb_data_format}})
            .set_page_size(src0_cb_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_src0_config);

    uint32_t src1_cb_index = CBIndex::c_1;
    CircularBufferConfig cb_src1_config =
        CircularBufferConfig(4 * single_tile_size, {{src1_cb_index, cb1_data_format}})
            .set_page_size(src1_cb_index, single_tile_mask_size);
    tt_metal::CreateCircularBuffer(program, core, cb_src1_config);

    uint32_t interm_cb_index = CBIndex::c_2;
    CircularBufferConfig cb_interm_config =
        CircularBufferConfig(num_interm_tiles * single_tile_size, {{interm_cb_index, cb_data_format}})
          .set_page_size(interm_cb_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_interm_config);

    uint32_t interm_cb_chol_index = CBIndex::c_3;
    CircularBufferConfig cb_interm_chol_config =
        CircularBufferConfig(num_input_tiles * single_tile_size, {{interm_cb_chol_index, cb_data_format}})
          .set_page_size(interm_cb_chol_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_interm_chol_config);

    uint32_t output_cb_index = tt::CBIndex::c_16;
    uint32_t num_output_tiles = 2;
    CircularBufferConfig cb_output_config =
        CircularBufferConfig(num_output_tiles * single_tile_size, {{output_cb_index, cb_data_format}})
            .set_page_size(output_cb_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_output_config);

    // Create the data movement kernels and the compute kernel
    std::vector<uint32_t> reader_compile_time_args;
    TensorAccessorArgs(*src0_dram_buffer).append_to(reader_compile_time_args);
    TensorAccessorArgs(*src1_dram_buffer).append_to(reader_compile_time_args);
    auto reader_id = tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "cholskey/tsolve_single_core/kernels/dataflow/reader_single_core_mm.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
            .compile_args = reader_compile_time_args});

    std::vector<uint32_t> writer_compile_time_args;
    TensorAccessorArgs(*dst_dram_buffer).append_to(writer_compile_time_args);
    auto writer_id = tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/dataflow/writer_single_core_mm.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = writer_compile_time_args});

    // Compile time arguments for the kernels
    // Note that these take effect at the kernel's compile time. Chaning these values will require recompilation of the
    // kernel. Having arguments at compile time allows the compiler to optimize the kernel for the specific use case.
    // Like applying loop unrolling, constant folding, etc.. resulting in a more efficient kernel.
    std::vector<uint32_t> compute_compile_time_args = {
        Mt,  // Mt
        Kt,  // Kt
        Nt   // Nt
    };
    tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "cholskey/tsolve_single_core/kernels/compute/tsolve.cpp",
        core,
        tt_metal::ComputeConfig{.math_fidelity = math_fidelity, .compile_args = compute_compile_time_args});

    // Set kernel arguments
    uint32_t src0_addr = src0_dram_buffer->address();
    uint32_t src1_addr = src1_dram_buffer->address();
    uint32_t dst_addr = dst_dram_buffer->address();
    tt_metal::SetRuntimeArgs(program, reader_id, core, {src0_addr, src1_addr, Mt, Kt, NUM_MASKS});

    tt_metal::SetRuntimeArgs(program, writer_id, core, {dst_addr, Mt, Kt, Nt});
    // NOTE: Note that we never set the runtime arguments for the compute kernel. This is because everything needed has
    // been set at compile time. The compute kernel does not need any runtime arguments to execute. And so we can skip
    // this step.

    // Upload the input data to the DRAM buffers, execute the kernels, wait for the result to be read into the output
    // buffer
    distributed::EnqueueWriteMeshBuffer(cq, src0_dram_buffer, a, false);
    distributed::EnqueueWriteMeshBuffer(cq, src1_dram_buffer, b, false);
    distributed::AddProgramToMeshWorkload(workload, std::move(program), device_range);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::EnqueueReadMeshBuffer(cq, output, dst_dram_buffer, true);
}

///////////////////////////////////////

int main() {
    bool pass = true;

    try {
        // Open device
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // parameters for the matrix multiplication
        const uint32_t LOOP_COUNT = 32U;
        const uint32_t MASK_COUNT = LOOP_COUNT + 1U;
        const uint32_t SRC0_SIZE = 3U;
        constexpr uint32_t M = TILE_HEIGHT;  // user-defined
        constexpr uint32_t N = TILE_WIDTH;  // user-defined
        constexpr uint32_t K = TILE_HEIGHT;  // user-defined

        static_assert(M % TILE_HEIGHT == 0, "M must be divisible by TILE_HEIGHT");
        static_assert(N % TILE_WIDTH == 0, "N must be divisible by TILE_WIDTH");
        static_assert(K % TILE_WIDTH == 0, "K must be divisible by TILE_WIDTH");

        // input vectors with various ranges of values
        std::mt19937 rng(std::random_device{}());
        std::uniform_int_distribution<uint16_t> dist(1, 255);
        std::vector<bfloat16> src0_vec{};
        std::vector<bfloat16> X_vector(TILE_HEIGHT * TILE_WIDTH);
        std::vector<uint16_t> src1_vec{};

        const size_t MASK_ELEM_SIZE = MASK_COUNT * TILE_WIDTH * TILE_HEIGHT;

        // Push back the A tile
        std::vector<bfloat16> A_tile(TILE_HEIGHT * TILE_WIDTH);
        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            const uint8_t diagonal = dist(rng) & 0x0F;

            for (size_t j = 0; j < i; j++) {
                A_tile[i * TILE_WIDTH + j] = bfloat16((dist(rng) & 0x0F) * diagonal);
            } 
            A_tile[i * TILE_WIDTH + i] = bfloat16(diagonal);
        }

        push_back_tile(src0_vec, A_tile);

        for (auto& v : X_vector) {
            v = bfloat16(dist(rng) & 0xFF);
        }

        // Push back indentity tile
        std::vector<bfloat16> identity_tile(TILE_HEIGHT *  TILE_WIDTH);
        for (int i = 0; i < identity_tile.size(); i++) {
            src0_vec.push_back(bfloat16(1.0f));
        }

        std::vector<bfloat16> B_tile(0);
        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            for (size_t j = 0; j < TILE_WIDTH; j++) {
                bfloat16 value{0.0f};
                for (size_t k = 0; k < TILE_WIDTH; k++) {
                    value += src0_vec[i*TILE_WIDTH + k] * X_vector[k*TILE_WIDTH + j];
                }
                B_tile.push_back(value);
            }
        }
        push_back_tile(src0_vec, B_tile);
        
        src1_vec.resize(TILE_WIDTH * TILE_HEIGHT);
        for (size_t idx = 0; idx < 32; idx++) {
            src1_vec[idx + TILE_WIDTH * idx] = static_cast<uint16_t>(0xFFFF);
        }

        for (size_t i = 0; i < LOOP_COUNT; i++) {
            size_t start_idx = i * TILE_WIDTH;
            std::vector<uint16_t> identity_matrix(TILE_HEIGHT * TILE_WIDTH);

            for (size_t idx = start_idx; idx < start_idx + TILE_WIDTH; idx++) {
                identity_matrix[idx] = static_cast<uint16_t>(0xFFFF);
            }
            push_back_tile(src1_vec, identity_matrix);
        }
        
        assert(src1_vec.size() == MASK_ELEM_SIZE);


        src0_vec = tilize_nfaces(src0_vec, SRC0_SIZE * TILE_HEIGHT, TILE_WIDTH);
        src1_vec = tilize_nfaces(src1_vec, MASK_COUNT * TILE_HEIGHT, TILE_WIDTH);

        // Invoke the matrix multiplication on the device
        std::vector<bfloat16> result_vec(TILE_HEIGHT * TILE_WIDTH);
        cholesky_single_core(src0_vec, src1_vec, result_vec, false, M, N, K, MASK_COUNT, mesh_device);
        
        // Reverse the tilization to get the result in the row-major format that the CPU expects
        result_vec = untilize_nfaces(result_vec, M, N);
        src0_vec = untilize_nfaces(src0_vec, M, K);

        fmt::print("Output vector of size {}\n", result_vec.size());

        std::vector<bfloat16> B_tile_normalized_golden(TILE_WIDTH * TILE_HEIGHT);
        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            for (size_t j = 0; j < TILE_WIDTH; j++) {
                B_tile_normalized_golden[i * TILE_WIDTH + j] = B_tile[i * TILE_WIDTH + j]/src0_vec[i * TILE_WIDTH + i];
            }
        }

        std::vector<bfloat16> A_tile_normalized_golden(TILE_WIDTH * TILE_HEIGHT);
        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            for (size_t j = 0; j < TILE_WIDTH; j++) {
                A_tile_normalized_golden[i * TILE_WIDTH + j] = A_tile[i * TILE_WIDTH + j]/A_tile[i * TILE_WIDTH + i];
            }
        }
        
#ifdef TSOLVE_DEBUG
        int ldx = 0;
        for (auto& src : B_tile_normalized_golden) {
            if (ldx < TILE_HEIGHT * TILE_WIDTH)
                std::cout << float(src) << std::endl;
            ++ldx;
        }
        fmt::println("-------Result vector-------");
        int idx = 0;
        for (auto& src : result_vec) {
            if (idx < TILE_HEIGHT * TILE_WIDTH)
                std::cout << float(src) << std::endl;
            ++idx;
        }
#endif  

        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            float max_dev = compute_relative_error(X_vector, result_vec, i * TILE_WIDTH);
            fmt::print("Found max deviation of {} at depth {} \n", max_dev, i);
        }

        float max_dev = compute_relative_error(X_vector, result_vec, TILE_HEIGHT * TILE_WIDTH);

        fmt::print("Metalium vs Golden -- PCC = {}\n", max_dev);
        TT_FATAL(max_dev < 0.1, "Deviation is too high. Result Deviation: {}, Expected PCC: 0.1", max_dev);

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
