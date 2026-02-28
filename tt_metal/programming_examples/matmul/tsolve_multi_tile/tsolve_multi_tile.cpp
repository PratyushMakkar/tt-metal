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

#include <chrono>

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

template <typename T>
void pretty_print_mat(const std::vector<std::vector<T>>& mat, const std::string name);

template <typename T>
std::vector<std::vector<T>> matmul_diag(
    const std::vector<std::vector<T>>& matA, const std::vector<std::vector<T>>& matB);

template <typename T>
std::vector<std::vector<T>> matmul_triangular_solve(std::vector<std::vector<T>> A, std::vector<std::vector<T>> B);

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

// Matrix multiplication using the accelerator.
// Input a and b as well as output are vectors of bfloat16. But in the tiled layout.
// The input a is of size MxK, input b is of size KxN, and the output c is of size MxN.
// For this function, M, N and N must be divisible by TILE_HEIGHT and TILE_WIDTH respectively as that is the native unit
// of computation on the accelerator.
void tsolve_single_core(
    const std::vector<bfloat16>& a,
    const std::vector<uint16_t>& b,
    std::vector<bfloat16>& output,
    bool bcast_batch,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t NUM_MASKS,
    uint32_t NUM_VECTORS,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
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
    distributed::ReplicatedBufferConfig buffer_config_C{.size = NUM_VECTORS * single_tile_size};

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

    uint32_t cb_inA_index = CBIndex::c_0;
    CircularBufferConfig cb_inA_config = CircularBufferConfig(2 * single_tile_size, {{cb_inA_index, cb_data_format}})
                                             .set_page_size(cb_inA_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_inA_config);

    uint32_t cb_inB_index = CBIndex::c_1;
    CircularBufferConfig cb_inB_config = CircularBufferConfig(2 * single_tile_size, {{cb_inB_index, cb_data_format}})
                                             .set_page_size(cb_inB_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_inB_config);

    uint32_t cb_mask_index = CBIndex::c_2;
    CircularBufferConfig cb_mask_config =
        CircularBufferConfig(33 * single_tile_size, {{cb_mask_index, cb1_data_format}})
            .set_page_size(cb_mask_index, single_tile_mask_size);
    tt_metal::CreateCircularBuffer(program, core, cb_mask_config);

    uint32_t cb_in0_index = CBIndex::c_3;
    uint32_t num_input_tiles = 3;
    CircularBufferConfig cb_in0_config =
        CircularBufferConfig(num_input_tiles * single_tile_size, {{cb_in0_index, cb_data_format}})
            .set_page_size(cb_in0_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_in0_config);

    uint32_t cb_interm_index = CBIndex::c_4;
    CircularBufferConfig cb_interm_config =
        CircularBufferConfig(num_input_tiles * single_tile_size, {{cb_interm_index, cb_data_format}})
            .set_page_size(cb_interm_index, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_interm_config);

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
        OVERRIDE_KERNEL_PREFIX "cholskey/tsolve_multi_tile/kernels/dataflow/reader_single_core_mm.cpp",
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
        Mt,          // Mt
        Kt,          // Kt
        Nt,          // Nt
        NUM_VECTORS  // Number of vectors to solve
    };
    tt_metal::CreateKernel(
        program,
        OVERRIDE_KERNEL_PREFIX "cholskey/tsolve_multi_tile/kernels/compute/tsolve_multi_tile.cpp",
        core,
        tt_metal::ComputeConfig{.math_fidelity = math_fidelity, .compile_args = compute_compile_time_args});

    // Set kernel arguments
    uint32_t src0_addr = src0_dram_buffer->address();
    uint32_t src1_addr = src1_dram_buffer->address();
    uint32_t dst_addr = dst_dram_buffer->address();
    tt_metal::SetRuntimeArgs(program, reader_id, core, {src0_addr, src1_addr, Mt, Kt, NUM_MASKS, NUM_VECTORS});
    tt_metal::SetRuntimeArgs(program, writer_id, core, {dst_addr, NUM_VECTORS, 1});
    // NOTE: Note that we never set the runtime arguments for the compute kernel. This is because everything needed has
    // been set at compile time. The compute kernel does not need any runtime arguments to execute. And so we can skip
    // this step.

    // Upload the input data to the DRAM buffers, execute the kernels, wait for the result to be read into the output
    // buffer
    distributed::AddProgramToMeshWorkload(workload, std::move(program), device_range);

    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < 1; i++) {
        distributed::EnqueueWriteMeshBuffer(cq, src0_dram_buffer, a, false);
        distributed::EnqueueWriteMeshBuffer(cq, src1_dram_buffer, b, false);
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::EnqueueReadMeshBuffer(cq, output, dst_dram_buffer, true);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    fmt::print("Solved vectors in {:.2f} ms \n", duration.count());
}

///////////////////////////////////////
void initialize_solution_tile(
    std::vector<bfloat16>& src_vec, std::mt19937& rng, std::uniform_int_distribution<uint16_t>& dist) {
    if (src_vec.size() != TILE_HEIGHT * TILE_WIDTH) {
        std::cout << "Did not recieve vector of intended size" << std::endl;
        exit(-1);
    }

    for (size_t i = 0; i < TILE_HEIGHT; i++) {
        // const uint8_t diagonal = dist(rng) & 0x0F;
        src_vec[i * TILE_WIDTH + i] = bfloat16(2.0f);
    }
}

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
        const uint32_t NUM_VECTORS = 10U;
        constexpr uint32_t M = TILE_HEIGHT;  // user-defined
        constexpr uint32_t N = TILE_WIDTH;   // user-defined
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
        initialize_solution_tile(A_tile, rng, dist);
        push_back_tile(src0_vec, A_tile);

        for (auto& v : X_vector) {
            v = bfloat16(1);
        }

        // Push back indentity tile
        std::vector<bfloat16> identity_tile(TILE_HEIGHT * TILE_WIDTH);
        for (int idx = 0; idx < identity_tile.size(); idx++) {
            src0_vec.push_back(bfloat16(1.0f));
        }

        std::vector<bfloat16> B_tile(0);
        for (size_t i = 0; i < TILE_HEIGHT; i++) {
            for (size_t j = 0; j < TILE_WIDTH; j++) {
                bfloat16 value{0.0f};
                for (size_t k = 0; k < TILE_WIDTH; k++) {
                    value += src0_vec[i * TILE_WIDTH + k] * X_vector[k * TILE_WIDTH + j];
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

        // Invoke the tsolve on the device with NUM_VECTORS vectors in a single kernel launch
        std::vector<bfloat16> result_vec(NUM_VECTORS * TILE_HEIGHT * TILE_WIDTH);

        auto start = std::chrono::high_resolution_clock::now();
        tsolve_single_core(src0_vec, src1_vec, result_vec, false, M, N, K, MASK_COUNT, NUM_VECTORS, mesh_device);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = end - start;
        fmt::print(
            "Solved {} vectors in {:.2f} ms ({:.2f} us/vector)\n",
            NUM_VECTORS,
            duration.count(),
            duration.count() * 1000.0 / NUM_VECTORS);

        // Reverse the tilization to get the result in the row-major format that the CPU expects
        result_vec = untilize_nfaces(result_vec, NUM_VECTORS * TILE_HEIGHT, TILE_WIDTH);

        // Validate each output tile against the expected X_vector (all ones)
        float worst_dev = 0.0f;
        for (size_t v = 0; v < NUM_VECTORS; v++) {
            size_t offset = v * TILE_HEIGHT * TILE_WIDTH;
            std::vector<bfloat16> single_result(
                result_vec.begin() + offset, result_vec.begin() + offset + TILE_HEIGHT * TILE_WIDTH);
            float max_dev = compute_relative_error(X_vector, single_result, TILE_HEIGHT * TILE_WIDTH);
            worst_dev = std::max(worst_dev, max_dev);
            if (max_dev >= 0.1) {
                // fmt::print("Vector {} FAILED -- max relative error = {}\n", v, max_dev);
            }
        }
        fmt::print("Worst max relative error across {} vectors: {}\n", NUM_VECTORS, worst_dev);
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
