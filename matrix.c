#include "matrix.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>


Matrix concatenate_matrix_and_vector(Matrix A, Vector b) {
    assert(A.rows == b.rows);
    Matrix concatenated = {A.rows, A.cols + 1, malloc(A.rows * (A.cols + 1) * sizeof(double))};
    for (int r = 0; r < A.rows; r++) {
        for (int c = 0; c < A.cols; c++) {
            concatenated.data[r * concatenated.cols + c] = A.data[r * A.cols + c];
        }
        concatenated.data[r * concatenated.cols + concatenated.cols - 1] = b.data[r];
    }
    return concatenated;
}


Matrix get_LU(Matrix mat) {
    for (int r1 = 0; r1 < mat.rows - 1; r1++) {
        for (int r2 = r1 + 1; r2 < mat.rows; r2++) {
            double multiplier = mat.data[r2 * mat.cols + r1] / mat.data[r1 * mat.cols + r1];
            for (int c = r1; c < mat.cols; c++) {
                mat.data[r2 * mat.cols + c] = mat.data[r2 * mat.cols + c] - multiplier * mat.data[r1 * mat.cols + c];
            }
        }
    }
    return mat;
}


Matrix gaussian_elim(Matrix A, Vector b) {
    Matrix triangular = concatenate_matrix_and_vector(A, b);
    for (int r1 = 0; r1 < triangular.rows - 1; r1++) {
        for (int r2 = r1 + 1; r2 < triangular.rows; r2++) {
            double multiplier = triangular.data[r2 * triangular.cols + r1] / triangular.data[r1 * triangular.cols + r1];
            for (int c = r1; c < triangular.cols; c++) {
                triangular.data[r2 * triangular.cols + c] = triangular.data[r2 * triangular.cols + c] - multiplier * triangular.data[r1 * triangular.cols + c];
            }
        }
    }
    return triangular;
}


LU_pair LU_decomp(Matrix mat) {
    assert(mat.rows == mat.cols);
    Matrix L = {mat.rows, mat.cols, malloc(mat.rows * mat.cols * sizeof(double))};
    Matrix U = {mat.rows, mat.cols, malloc(mat.rows * mat.cols * sizeof(double))};
    for (int i = 0; i < mat.rows * mat.cols; i++) {
        L.data[i] = 0.0;
        U.data[i] = mat.data[i];
    }
    for (int r = 0; r < mat.rows; r++) {
        L.data[r * mat.cols + r] = 1.0;
    }
    for (int r1 = 0; r1 < mat.rows - 1; r1++) {
        assert(U.data[r1 * U.cols + r1] != 0.0);
        for (int r2 = r1 + 1; r2 < mat.rows; r2++) {
            double multiplier = U.data[r2 * U.cols + r1] / U.data[r1 * U.cols + r1];
            for (int c = r1; c < U.cols; c++) {
                U.data[r2 * U.cols + c] = U.data[r2 * U.cols + c] - multiplier * U.data[r1 * U.cols + c];
            }
            L.data[r2 * L.cols + r1] = multiplier;
        }
    }
    return (LU_pair){L, U};
}


Vector back_substitute(Matrix triangular) {
    assert(triangular.cols == triangular.rows + 1);
    Vector results = {triangular.rows, malloc(triangular.rows * sizeof(double))};
    for (int i = triangular.rows - 1; i >= 0; i--) {
        double sum = triangular.data[i * triangular.cols + triangular.cols - 1];
        for (int j = i + 1; j < triangular.rows; j++) {
            sum -= triangular.data[i * triangular.cols + j] * results.data[j];
        }
        results.data[i] = sum / triangular.data[i * triangular.cols + i];
    }
    return results;
}


Vector forward_substitute(Matrix triangular) {
    assert(triangular.cols == triangular.rows + 1);
    Vector results = {triangular.rows, malloc(triangular.rows * sizeof(double))};
    for (int i = 0; i < triangular.rows; i++) {
        double sum = triangular.data[i * triangular.cols + triangular.cols - 1];
        for (int j = 0; j < i; j++) {
            sum -= triangular.data[i * triangular.cols + j] * results.data[j];
        }
        results.data[i] = sum / triangular.data[i * triangular.cols + i];
    }
    return results;
}


QR_pair QR_decomp(Matrix A) {
    assert(A.rows >= A.cols);
    int cols = A.cols;
    Matrix Q = {A.rows, cols, malloc((size_t)A.rows * cols * sizeof(double))};
    Matrix R = {cols, cols, calloc((size_t)cols * cols, sizeof(double))};
    for (size_t i = 0; i < (size_t)A.rows * cols; i++) {
        Q.data[i] = A.data[i];
    }

    for (int col = 0; col < cols; col++) {
        double norm = 0.0;
        for (int row = 0; row < A.rows; row++) {
            norm = hypot(norm, Q.data[row * cols + col]);
        }
        assert(norm > 0.0);
        R.data[col * cols + col] = norm;
        for (int row = 0; row < A.rows; row++) {
            Q.data[row * cols + col] /= norm;
        }

        for (int next = col + 1; next < cols; next++) {
            double projection = 0.0;
            for (int row = 0; row < A.rows; row++) {
                projection += Q.data[row * cols + col] * Q.data[row * cols + next];
            }
            R.data[col * cols + next] = projection;
            for (int row = 0; row < A.rows; row++) {
                Q.data[row * cols + next] -= projection * Q.data[row * cols + col];
            }
        }
    }
    return (QR_pair){Q, R};
}


SVD_triplet SVD_decomp(Matrix A) {
    assert(A.rows >= A.cols && A.cols > 0);
    int cols = A.cols;
    size_t count = (size_t)A.rows * cols;
    Matrix U = {A.rows, cols, malloc(count * sizeof(double))};
    Vector S = {cols, malloc(cols * sizeof(double))};
    Matrix V = {cols, cols, calloc((size_t)cols * cols, sizeof(double))};
    assert(U.data && S.data && V.data);

    double scale = 0.0;
    for (size_t i = 0; i < count; i++) {
        scale = fmax(scale, fabs(A.data[i]));
    }
    if (scale == 0.0) {
        scale = 1.0;
    }
    for (size_t i = 0; i < count; i++) {
        U.data[i] = A.data[i] / scale;
    }
    for (int col = 0; col < cols; col++) {
        V.data[(size_t)col * cols + col] = 1.0;
    }

    Matrix factors[] = {U, V};
    double tolerance = DBL_EPSILON * A.rows;
    int rotated = 1;
    for (int sweep = 0; sweep < 50 && rotated; sweep++) {
        rotated = 0;
        for (int p = 0; p < cols; p++) {
            for (int q = p + 1; q < cols; q++) {
                double pp = 0.0, qq = 0.0, pq = 0.0;
                for (int row = 0; row < A.rows; row++) {
                    double *u = U.data + (size_t)row * cols;
                    pp += u[p] * u[p];
                    qq += u[q] * u[q];
                    pq += u[p] * u[q];
                }
                if (fmin(pp, qq) <= tolerance * tolerance ||
                    fabs(pq) <= tolerance * sqrt(pp * qq)) {
                    continue;
                }

                double delta = (qq - pp) / 2.0;
                double t = pq / (delta + copysign(hypot(delta, pq), delta));
                double c = 1.0 / hypot(1.0, t);
                double s = c * t;
                for (int i = 0; i < 2; i++) {
                    for (int row = 0; row < factors[i].rows; row++) {
                        double *values = factors[i].data + (size_t)row * cols;
                        double x = values[p];
                        values[p] = c * x - s * values[q];
                        values[q] = s * x + c * values[q];
                    }
                }
                rotated = 1;
            }
        }
    }
    assert(!rotated);

    for (int col = 0; col < cols; col++) {
        double sum = 0.0;
        for (int row = 0; row < A.rows; row++) {
            double value = U.data[(size_t)row * cols + col];
            sum += value * value;
        }
        S.data[col] = sqrt(sum);
    }

    double cutoff = tolerance;
    for (int col = 0; col < cols; col++) {
        int largest = col;
        for (int next = col + 1; next < cols; next++) {
            if (S.data[next] > S.data[largest]) {
                largest = next;
            }
        }
        double norm = S.data[largest];
        if (col == 0) {
            cutoff *= fmax(1.0, norm);
        }
        S.data[largest] = S.data[col];
        S.data[col] = norm * scale;
        if (largest != col) {
            for (int i = 0; i < 2; i++) {
                for (int row = 0; row < factors[i].rows; row++) {
                    double *values = factors[i].data + (size_t)row * cols;
                    double value = values[col];
                    values[col] = values[largest];
                    values[largest] = value;
                }
            }
        }

        if (norm <= cutoff) {
            S.data[col] = 0.0;
            int basis = 0;
            double smallest = INFINITY;
            for (int row = 0; row < A.rows; row++) {
                double *u = U.data + (size_t)row * cols;
                double sum = 0.0;
                for (int prev = 0; prev < col; prev++) {
                    sum += u[prev] * u[prev];
                }
                if (sum < smallest) {
                    smallest = sum;
                    basis = row;
                }
            }

            /* Project a coordinate vector onto the remaining left subspace */
            norm = 0.0;
            double *basis_values = U.data + (size_t)basis * cols;
            for (int row = 0; row < A.rows; row++) {
                double *u = U.data + (size_t)row * cols;
                double value = (row == basis);
                for (int prev = 0; prev < col; prev++) {
                    value -= u[prev] * basis_values[prev];
                }
                u[col] = value;
                norm += value * value;
            }
            norm = sqrt(norm);
        }
        for (int row = 0; row < A.rows; row++) {
            U.data[(size_t)row * cols + col] /= norm;
        }
    }
    return (SVD_triplet){U, S, V};
}
