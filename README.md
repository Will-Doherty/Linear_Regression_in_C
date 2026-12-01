# Regression Demos in C

Small C programs that demonstrate single-variable and multivariable linear regression on synthetic data. A writeup of the mathematics can be found in `solving_linear_regression.md`.

## 1 Univariate Regression

This uses a simple least-squares fit for a single predictor, minimizing $\sum_i (y_i - \beta x_i)^2$. The closed-form solution reduces to

$$
\beta = \frac{\sum_i x_i y_i}{\sum_i x_i^2}
$$

Build and run using `./compile.sh -s`.

## 2 Multivariate Regression

Run `./compile.sh -m` to compare the coefficients and solve times for Cholesky, QR, and SVD on the same data.
