
#ifndef __CHOLSKEY_GOLDEN_HPP__
#define __CHOLSKEY_GOLDEN_HPP__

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

#endif