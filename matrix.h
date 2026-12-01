#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    int rows;
    int cols;
    double *data;
} Matrix;

typedef struct {
    int rows;
    double *data;
} Vector;

typedef struct {
    Matrix L;
    Matrix U;
} LU_pair;

typedef struct {
    Matrix Q;
    Matrix R;
} QR_pair;

typedef struct {
    Matrix U;
    Vector S;
    Matrix V;
} SVD_triplet;

Matrix concatenate_matrix_and_vector(Matrix A, Vector b);
Matrix get_LU(Matrix mat);
Matrix gaussian_elim(Matrix A, Vector b);
LU_pair LU_decomp(Matrix mat);
Vector back_substitute(Matrix triangular);
Vector forward_substitute(Matrix triangular);
QR_pair QR_decomp(Matrix A);
SVD_triplet SVD_decomp(Matrix A);

#endif
