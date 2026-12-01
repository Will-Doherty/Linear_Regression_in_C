#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "matrix.h"

typedef struct {
    uint64_t state;
} rng_state;

typedef struct {
    Matrix inputs;
    double *outputs;
} regression_data;

#define MATRIX_AT(matrix, row, col) ((matrix).data[(row) * (matrix).cols + (col)])

static uint32_t rng_next_u32(rng_state *rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + 1;
    {
        uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = (uint32_t)(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }
}

static void rng_seed(rng_state *rng, uint64_t seed) {
    rng->state = seed;
    (void)rng_next_u32(rng);
}

static float rng_uniform_01(rng_state *rng) {
    return (float)rng_next_u32(rng) / (float)UINT32_MAX;
}

static size_t rng_bounded(rng_state *rng, size_t upper_bound) {
    return (size_t)(rng_next_u32(rng) % upper_bound);
}

static float make_noise(rng_state *rng) {
    return -0.1f + 0.2f * rng_uniform_01(rng);
}

static Matrix create_matrix(int rows, int cols) {
    Matrix matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    matrix.data = calloc((size_t)rows * cols, sizeof(*matrix.data));
    if (matrix.data == NULL) {
        matrix.rows = 0;
        matrix.cols = 0;
    }
    return matrix;
}

static void free_matrix(Matrix *matrix) {
    free(matrix->data);
    matrix->data = NULL;
    matrix->rows = 0;
    matrix->cols = 0;
}

static float *make_data_range(float min, float max, size_t n_datapoints) {
    size_t i;
    float *data_range = malloc(n_datapoints * sizeof(*data_range));
    if (data_range == NULL) {
        return NULL;
    }

    for (i = 0; i < n_datapoints; ++i) {
        float t = (float)(i + 1) / (float)(n_datapoints - 1);
        data_range[i] = min + (max - min) * t;
    }

    return data_range;
}

static regression_data create_regression_data(int n_datapoints, int n_predictors, rng_state *rng) {
    regression_data data;
    float *coefficients = NULL;
    float *data_range = NULL;
    int i;
    int j;

    data.inputs = create_matrix(n_datapoints, n_predictors);
    data.outputs = malloc(n_datapoints * sizeof(*data.outputs));
    if (data.inputs.data == NULL || data.outputs == NULL) {
        free_matrix(&data.inputs);
        free(data.outputs);
        data.outputs = NULL;
        return data;
    }

    coefficients = malloc(n_predictors * sizeof(*coefficients));
    data_range = make_data_range(-100.0f, 100.0f, n_datapoints);
    if (coefficients == NULL || data_range == NULL) {
        free(coefficients);
        free(data_range);
        free_matrix(&data.inputs);
        free(data.outputs);
        data.outputs = NULL;
        return data;
    }

    for (j = 0; j < n_predictors; ++j) {
        coefficients[j] = (float)j;
    }

    for (i = 0; i < n_datapoints; ++i) {
        float output = 0.0f;
        for (j = 0; j < n_predictors; ++j) {
            float value = data_range[rng_bounded(rng, n_datapoints)];
            MATRIX_AT(data.inputs, i, j) = value;
            output += coefficients[j] * value;
        }
        data.outputs[i] = output + make_noise(rng);
    }

    free(coefficients);
    free(data_range);
    return data;
}

static void free_regression_data(regression_data *data) {
    free_matrix(&data->inputs);
    free(data->outputs);
    data->outputs = NULL;
}

static Matrix transpose_matrix(const Matrix *input) {
    Matrix output = create_matrix(input->cols, input->rows);
    int r;
    int c;

    if (output.data == NULL) {
        return output;
    }

    for (r = 0; r < input->rows; ++r) {
        for (c = 0; c < input->cols; ++c) {
            MATRIX_AT(output, c, r) = MATRIX_AT((*input), r, c);
        }
    }

    return output;
}

static Matrix matrix_multiply(const Matrix *input1, const Matrix *input2) {
    Matrix output;
    int i;
    int j;
    int k;

    if (input1->cols != input2->rows) {
        output.rows = 0;
        output.cols = 0;
        output.data = NULL;
        return output;
    }

    output = create_matrix(input1->rows, input2->cols);
    if (output.data == NULL) {
        return output;
    }

    for (i = 0; i < input1->rows; ++i) {
        for (j = 0; j < input2->cols; ++j) {
            double sum = 0.0;
            for (k = 0; k < input1->cols; ++k) {
                sum += MATRIX_AT((*input1), i, k) * MATRIX_AT((*input2), k, j);
            }
            MATRIX_AT(output, i, j) = sum;
        }
    }

    return output;
}

static Matrix cholesky_decomposition(const Matrix *input) {
    Matrix lower = create_matrix(input->rows, input->cols);
    int i;
    int j;
    int k;

    if (lower.data == NULL || input->rows != input->cols) {
        free_matrix(&lower);
        lower.data = NULL;
        return lower;
    }

    for (i = 0; i < input->rows; ++i) {
        for (j = 0; j <= i; ++j) {
            double sum = MATRIX_AT((*input), i, j);
            for (k = 0; k < j; ++k) {
                sum -= MATRIX_AT(lower, i, k) * MATRIX_AT(lower, j, k);
            }
            if (i == j) {
                if (sum <= 0.0) {
                    free_matrix(&lower);
                    lower.data = NULL;
                    return lower;
                }
                MATRIX_AT(lower, i, j) = sqrt(sum);
            } else {
                MATRIX_AT(lower, i, j) = sum / MATRIX_AT(lower, j, j);
            }
        }
    }

    return lower;
}

static Matrix invert_matrix_cholesky(const Matrix *input) {
    Matrix lower = cholesky_decomposition(input);
    Matrix inv_lower;
    Matrix inverse;
    int i;
    int j;
    int k;

    inverse.rows = 0;
    inverse.cols = 0;
    inverse.data = NULL;

    if (lower.data == NULL) {
        return inverse;
    }

    inv_lower = create_matrix(input->rows, input->cols);
    inverse = create_matrix(input->rows, input->cols);
    if (inv_lower.data == NULL || inverse.data == NULL) {
        free_matrix(&lower);
        free_matrix(&inv_lower);
        free_matrix(&inverse);
        inverse.data = NULL;
        return inverse;
    }

    for (i = 0; i < input->rows; ++i) {
        for (j = 0; j <= i; ++j) {
            if (i == j) {
                MATRIX_AT(inv_lower, i, j) = 1.0 / MATRIX_AT(lower, i, i);
            } else {
                double sum = 0.0;
                for (k = j; k < i; ++k) {
                    sum += MATRIX_AT(lower, i, k) * MATRIX_AT(inv_lower, k, j);
                }
                MATRIX_AT(inv_lower, i, j) = -sum / MATRIX_AT(lower, i, i);
            }
        }
    }

    for (i = 0; i < input->rows; ++i) {
        for (j = 0; j < input->cols; ++j) {
            double sum = 0.0;
            for (k = 0; k < input->rows; ++k) {
                sum += MATRIX_AT(inv_lower, k, i) * MATRIX_AT(inv_lower, k, j);
            }
            MATRIX_AT(inverse, i, j) = sum;
        }
    }

    free_matrix(&lower);
    free_matrix(&inv_lower);
    return inverse;
}

static Matrix solve_cholesky(const Matrix *x, const double *y) {
    Matrix y_mat = create_matrix(x->rows, 1);
    Matrix xt = {0, 0, NULL};
    Matrix xtx = {0, 0, NULL};
    Matrix inv_xtx = {0, 0, NULL};
    Matrix xty = {0, 0, NULL};
    Matrix beta = {0, 0, NULL};
    int i;

    if (y_mat.data == NULL) {
        return beta;
    }

    for (i = 0; i < x->rows; ++i) {
        MATRIX_AT(y_mat, i, 0) = y[i];
    }

    xt = transpose_matrix(x);
    if (xt.data == NULL) {
        goto cleanup;
    }

    xtx = matrix_multiply(&xt, x);
    if (xtx.data == NULL) {
        goto cleanup;
    }

    inv_xtx = invert_matrix_cholesky(&xtx);
    if (inv_xtx.data == NULL) {
        goto cleanup;
    }

    xty = matrix_multiply(&xt, &y_mat);
    if (xty.data == NULL) {
        goto cleanup;
    }

    beta = matrix_multiply(&inv_xtx, &xty);

cleanup:
    free_matrix(&y_mat);
    free_matrix(&xt);
    free_matrix(&xtx);
    free_matrix(&inv_xtx);
    free_matrix(&xty);
    return beta;
}

static double project_onto_column(Matrix matrix, int col, const double *y) {
    double sum = 0.0;
    for (int row = 0; row < matrix.rows; row++) {
        sum += MATRIX_AT(matrix, row, col) * y[row];
    }
    return sum;
}

static Matrix solve_qr(const Matrix *x, const double *y) {
    Vector projected = {x->cols, malloc(x->cols * sizeof(double))};
    if (projected.data == NULL) {
        return (Matrix){0};
    }
    QR_pair qr = QR_decomp(*x);
    for (int col = 0; col < x->cols; col++) {
        projected.data[col] = project_onto_column(qr.Q, col, y);
    }
    Matrix triangular = concatenate_matrix_and_vector(qr.R, projected);
    Vector beta = back_substitute(triangular);
    free(projected.data);
    free(qr.Q.data);
    free(qr.R.data);
    free(triangular.data);
    return (Matrix){beta.rows, 1, beta.data};
}

static Matrix solve_svd(const Matrix *x, const double *y) {
    Matrix beta = create_matrix(x->cols, 1);
    if (beta.data == NULL) {
        return beta;
    }
    SVD_triplet svd = SVD_decomp(*x);
    for (int col = 0; col < x->cols; col++) {
        if (svd.S.data[col] == 0.0) {
            continue;
        }
        double weight = project_onto_column(svd.U, col, y) / svd.S.data[col];
        for (int row = 0; row < x->cols; row++) {
            beta.data[row] += MATRIX_AT(svd.V, row, col) * weight;
        }
    }
    free(svd.U.data);
    free(svd.S.data);
    free(svd.V.data);
    return beta;
}

int main(void) {
    const int n = 100000;
    const int n_predictors = 10;
    regression_data data;
    rng_state rng;
    const struct {
        const char *name;
        Matrix (*solve)(const Matrix *, const double *);
    } solvers[] = {
        {"Cholesky", solve_cholesky},
        {"QR", solve_qr},
        {"SVD", solve_svd},
    };
    rng_seed(&rng, (uint64_t)time(NULL));
    data = create_regression_data(n, n_predictors, &rng);

    int status = 0;
    for (size_t method = 0; method < sizeof(solvers) / sizeof(solvers[0]); method++) {
        clock_t start = clock();
        Matrix beta = solvers[method].solve(&data.inputs, data.outputs);
        clock_t stop = clock();
        if (beta.data == NULL) {
            fprintf(stderr, "%s failed to solve regression system\n", solvers[method].name);
            status = 1;
            continue;
        }

        double duration_ms = 1000.0 * (double)(stop - start) / (double)CLOCKS_PER_SEC;
        printf("%s solver took %.3f milliseconds\n", solvers[method].name, duration_ms);
        printf("Calculated coefficients vs. Original coefficients:\n");
        for (int i = 0; i < n_predictors; i++) {
            printf("beta[%d]: %.6f (Original: %.1f)\n", i, beta.data[i], (double)i);
        }
        printf("\n");
        free_matrix(&beta);
    }

    free_regression_data(&data);
    return status;
}
