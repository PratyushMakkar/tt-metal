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

static std::string name = "CHOLSKEY";

template<typename T> 
void pretty_print_mat(const std::vector<std::vector<T>>& mat, const std::string name);

template<typename T> 
std::vector<std::vector<T>> matmul_diag (const std::vector<std::vector<T>>& matA, const std::vector<std::vector<T>>& matB);

template<typename T> 
std::vector<std::vector<T>> matmul_triangular_solve (std::vector<std::vector<T>> A, std::vector<std::vector<T>> B);

template<typename T>
std::vector<std::vector<T>> matmul_triangular_solve (std::vector<std::vector<T>> A, std::vector<std::vector<T>> B) 
{
    const size_t DIM = A.size();

    for (size_t i = 0; i < DIM; ++i) {
        const T diag_value = A[i][i];

        // Normalize the diagonal to 1. This is an O(1) mask computation.
        for (size_t j = 0; j < DIM; ++j) {
            A[j][i] /= diag_value;
            B[j][i] /= diag_value;
        }
    }

    pretty_print_mat<T>(A, "A");
    pretty_print_mat<T>(B, "B");

    std::vector<std::vector<T>> X;
    X.resize(DIM);
    for (auto& col : X) {
        col.resize(DIM);
    }

    for (size_t i = 0; i < DIM; ++i) {
        // Matmul operations
        const std::vector<std::vector<T>> interm = matmul_diag(A, X);
        
        // This is a row-wise subtraction and requires a mask
        for (size_t j = 0; j < DIM; ++j) {
            X[j][i] = B[j][i] - interm[j][i];
        }
        pretty_print_mat<T>(X, "X");
    }

    return X;
}

template<typename T> 
void matmul_cholskey(std::vector<std::vector<T>>& mat) {
    const size_t DIM = mat.size();
    
    for (size_t col = 0; col < DIM; ++col) {
        std::vector<T>& col_vector = mat[col];

        // This is a mask generation + Elemwise Division
        T col_sqrt = static_cast<T>(
                std::sqrt(static_cast<float>(col_vector[col])));
        for (size_t row = col; row < DIM; row++) {
            col_vector[row] /= col_sqrt;
        }

        // This sequence maps to a sequence of Mask operation 
        std::vector<std::vector<T>> col_matrix = {};
        std::vector<std::vector<T>> col_matrix_transpose = {};

        col_matrix.resize(DIM);
        col_matrix_transpose.resize(DIM);

        for (size_t i = 0; i < DIM; i++) {
            col_matrix[i].resize(DIM);
            col_matrix_transpose[i].resize(DIM);
        }

        for (size_t i = col; i < DIM; i++) {
            col_matrix[col][i] = col_vector[i];
            col_matrix_transpose[i][col] = col_vector[i];
        }
        
        // Maps to matmuls
        std::vector<std::vector<T>> mat_product = matmul_diag<T>(col_matrix, col_matrix_transpose);

        // This is simply a SUBTRACTION operation inside the kernrls
        for (size_t i = col + 1; i < DIM; i++) {
            for (size_t j = col + 1; j < DIM; ++j) {
                mat[i][j] -= mat_product[i][j];
            }
        }
    }   
}

template<typename T> std::vector<std::vector<T>> 
matmul_diag (const std::vector<std::vector<T>>& matA,
    const std::vector<std::vector<T>>& matB) 
{
    std::vector<std::vector<T>> result = {};
    result.resize(matA.size());
    for (size_t i = 0; i < result.size(); i++) {
        result[i].resize(matA[i].size());
    }

    for (size_t col = 0; col < matA.size(); ++col) {
        for (size_t row = 0; row < matA.size(); ++row) {
            for (size_t i = 0; i < matA.size(); ++i) {
                result[col][row] += matA[i][row] * matB[col][i];
            }
        }
    }

    return result;
}

template<typename T> 
void pretty_print_mat(const std::vector<std::vector<T>>& mat, const std::string name) {
    std::cout << "Printing Matrix : " << name << std::endl;
    for (size_t row = 0; row < mat.size(); row++) {
        for (size_t col = 0; col < mat.size(); col++) {
            std::cout << static_cast<float>(mat[col][row]) << " ";
        }
        std::cout << std::endl;
    } 
}

std::vector<std::vector<bfloat16>> 
golden_cholskey_impl (const std::vector<std::vector<bfloat16>>& mat) 
{      
    std::vector<std::vector<bfloat16>> chol_mat = {};
    
    // Copying over the old matrix
    chol_mat.resize(mat.size());
    for (size_t col = 0; col < mat.size(); ++col) {
        chol_mat[col] = mat[col];
    }

    for (size_t col = 0; col < chol_mat.size(); ++col) {
        std::vector<bfloat16>& col_vector = chol_mat[col];
        col_vector[0] = bfloat16(std::sqrt(static_cast<float>(col_vector[0])));
        for (size_t elem = 1; elem < col_vector.size(); elem++) {
            col_vector[elem] /= col_vector[0];
        }

        for (size_t col_vector = col+1; col_vector < chol_mat.size(); col_vector++) {
            for (size_t row_vector = col_vector; row_vector < chol_mat.size(); row_vector++) {
                chol_mat[col_vector][row_vector] -= 
                    bfloat16(static_cast<float>(chol_mat[col][col_vector]) * static_cast<float>(chol_mat[col][row_vector]));
            }
        }
    }
    return chol_mat;
}

void golden_matmul(
    const std::vector<bfloat16>& a,
    const std::vector<bfloat16>& b,
    std::vector<bfloat16>& output,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    std::vector<bfloat16> c_bf(M * N, 0);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            std::uint32_t idx_c = j + (i * N);
            std::uint32_t idx_a = i * K;
            std::uint32_t idx_b = j;
            float c_f = 0;
            for (int k_m = 0; k_m < K; k_m++) {
                c_f += static_cast<float>(a[idx_a]) * static_cast<float>(b[idx_b]);
                idx_a += 1;
                idx_b += N;
            }
            output.at(idx_c) = bfloat16(c_f);
        }
    }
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
    uint32_t num_input_tiles = 2;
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
        CircularBufferConfig(num_interm_tiles * single_tile_size, {{interm_cb_chol_index, cb_data_format}})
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
        OVERRIDE_KERNEL_PREFIX "cholskey/cholskey_single_core/kernels/dataflow/reader_single_core_mm.cpp",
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
        OVERRIDE_KERNEL_PREFIX "cholskey/cholskey_single_core/kernels/compute/cholskey.cpp",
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

int b_main() {
    std::vector<std::vector<float>> matrix = {
        {6, 15, 55},
        {15, 55, 225},
        {55, 225, 979}
    };

    std::vector<std::vector<float>> A = {
        {2, 3, 1},
        {0, 1, -2},
        {0, 0, 1}
    };

    std::vector<std::vector<float>> B = {
        {4, 1, 2},
        {2, 3, 5},
        {1, 0 , 4}
    };
    
    std::string name_trsm = "TRSM KERNEL IMPLEMENTATION";
    auto X = matmul_triangular_solve<float>(A, B);
    pretty_print_mat<float>(X, name_trsm);

    matmul_cholskey<float>(matrix);
    pretty_print_mat<float>(matrix, name);

    exit(0);
}

int main() {
    bool pass = true;

    try {
        // Open device
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // parameters for the matrix multiplication
        const uint32_t COL_COUNT = 4;
        const uint32_t MASK_COUNT = COL_COUNT * 3U;
        constexpr uint32_t M = TILE_HEIGHT;  // user-defined
        constexpr uint32_t N = TILE_WIDTH;  // user-defined
        constexpr uint32_t K = TILE_HEIGHT;  // user-defined

        static_assert(M % TILE_HEIGHT == 0, "M must be divisible by TILE_HEIGHT");
        static_assert(N % TILE_WIDTH == 0, "N must be divisible by TILE_WIDTH");
        static_assert(K % TILE_WIDTH == 0, "K must be divisible by TILE_WIDTH");

        // input vectors with various ranges of values
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(1.0f, 10.0f);
        std::vector<bfloat16> src0_vec(M * K);
        std::vector<uint16_t> src1_vec{};

        const size_t MASK_ELEM_SIZE = MASK_COUNT * TILE_WIDTH * TILE_HEIGHT;

        //for (bfloat16& v : src0_vec) {
            //v = bfloat16(dist(rng));
        //}
        src0_vec[0] = bfloat16(4.0f);

        src0_vec[TILE_WIDTH] = bfloat16(2.0f);
        src0_vec[TILE_WIDTH + 1] = bfloat16(5.0f);

        src0_vec[2*TILE_WIDTH] = bfloat16(2.0f);
        src0_vec[2*TILE_WIDTH + 1] = bfloat16(2.0f);
        src0_vec[2*TILE_WIDTH + 2] = bfloat16(5.25f);

        src0_vec[3*TILE_WIDTH] = bfloat16(1.0f);
        src0_vec[3*TILE_WIDTH + 1] = bfloat16(2.5f);
        src0_vec[3*TILE_WIDTH + 2] = bfloat16(3.0f);
        src0_vec[3*TILE_WIDTH + 3] = bfloat16(6.25f);


        for (size_t col = 0; col < COL_COUNT; ++col) {
            std::vector<uint16_t> untilized_data(TILE_WIDTH * TILE_HEIGHT);

            untilized_data[col * TILE_WIDTH + col] = static_cast<uint16_t>(0xFFFF);
            push_back_tile<uint16_t>(src1_vec, untilized_data);

            for (size_t _it = col; _it < TILE_WIDTH; _it++) {
                untilized_data[col * TILE_WIDTH + _it] = static_cast<uint16_t>(0xFFFF);
            }
            push_back_tile<uint16_t>(src1_vec, untilized_data);

            std::fill(untilized_data.begin(), untilized_data.end(), 0xFFFF);
            for (size_t _it = 0; _it < TILE_HEIGHT; _it++) {
                untilized_data[_it * TILE_WIDTH + col] = 0;
            }
            push_back_tile<uint16_t>(src1_vec, untilized_data);
        }

        assert(src1_vec.size() == MASK_ELEM_SIZE);
        std::cout << "THE src value is" << src1_vec[0] << std::endl;
        /*
        size_t idx = 0;
        for (uint16_t& v : src1_vec) {
            v = 0;
        }
        src1_vec[0] = static_cast<uint16_t>(0xFFFF);

        for (size_t i = 0; i < TILE_WIDTH; i++) {
            src1_vec[(TILE_HEIGHT * TILE_WIDTH)+ i] = static_cast<uint16_t>(0xFFFF);
        }

        for (size_t i = 0; i < TILE_HEIGHT * TILE_WIDTH; i++) {
            src1_vec[(2 * TILE_HEIGHT * TILE_WIDTH)+ (i)] = bfloat16(0.0f);
            if (i % TILE_HEIGHT != 0) {
                src1_vec[(2 * TILE_HEIGHT * TILE_WIDTH)+ (i)] = static_cast<uint16_t>(0xFFFF);
            }
        }
        
        src1_vec[TILE_WIDTH + 1] = static_cast<uint16_t>(0xFFFF);

        for (size_t i = 0; i < TILE_WIDTH; i++) {
            src1_vec[(TILE_HEIGHT * TILE_WIDTH)+ i] = static_cast<uint16_t>(0xFFFF);
        }

        for (size_t i = 0; i < TILE_HEIGHT * TILE_WIDTH; i++) {
            src1_vec[(2 * TILE_HEIGHT * TILE_WIDTH)+ (i)] = bfloat16(0.0f);
            if (i % TILE_HEIGHT != 0) {
                src1_vec[(2 * TILE_HEIGHT * TILE_WIDTH)+ (i)] = static_cast<uint16_t>(0xFFFF);
            }
        }
        */
        // Golden Matmul running on CPU so we can compare later
        std::vector<bfloat16> golden_vec(TILE_HEIGHT * TILE_WIDTH, 0);

        // Tilize the input vectors to match the expected tiled layout for the device
        // The Tenstorrent hardware operates on data in 32x32 tiles rather than standard row-major format.
        // tilize_nfaces() converts the input matrices from row-major layout to the tiled layout expected by the device.
        // This transformation groups elements into 32x32 blocks and reorders them in memory so that each tile
        // (32x32 elements) is stored contiguously. This matches the native data access patterns of the matrix engine
        // and enables efficient operations on the accelerator.
        src0_vec = tilize_nfaces(src0_vec, TILE_HEIGHT, TILE_WIDTH);
        src1_vec = tilize_nfaces(src1_vec, MASK_COUNT * TILE_HEIGHT, TILE_WIDTH);

        // Invoke the matrix multiplication on the device
        constexpr uint32_t RESULT_VEC_SIZE = TILE_HEIGHT * TILE_WIDTH;

        std::vector<bfloat16> result_vec(RESULT_VEC_SIZE);
        cholesky_single_core(src0_vec, src1_vec, result_vec, false, M, N, K, MASK_COUNT, mesh_device);
        
        // Reverse the tilization to get the result in the row-major format that the CPU expects
        result_vec = untilize_nfaces(result_vec, M, N);
        src0_vec = untilize_nfaces(src0_vec, M, K);

        fmt::print("Output vector of size {}\n", result_vec.size());

        // Calculate the Pearson correlation coefficient (PCC) between the golden vector and the result vector
        // This is a measure of how similar the two vectors are.
        // A PCC close to 1 indicates that the two vectors are very similar.
        int idx = 0;
        for (auto& src : result_vec) {
            if (idx < 4 * TILE_WIDTH)
                std::cout << float(src) << std::endl;
            ++idx;
        }

        std::cout << "THE RESULTS ARE " << std::endl;
        idx = 0;
        for (size_t i = 0; i < 32; ++i) {
            std::cout << float(src0_vec[32*i]) << std::endl;
        }
        
        float pearson = check_bfloat16_vector_pcc(golden_vec, result_vec);
        fmt::print("Metalium vs Golden -- PCC = {}\n", pearson);
        TT_FATAL(pearson > 0.97, "PCC not high enough. Result PCC: {}, Expected PCC: 0.97", pearson);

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
