
## 1. Introduction

This document explains the algorithms used in my code. It first derives the OLS solution to linear regression, then discusses numerical difficulties that can arise in computing it and the methods I've used to address them.

## 2. Solving the normal equations &ndash; the basic case

Start from the ordinary least squares objective
$$
\min_\beta \|y - X\beta\|^2
\tag 1
$$
Taking the gradient with respect to $\beta$ and setting it to zero gives
$$
-2X^\top(y - X\beta) = 0
\tag 2
$$
which simplifies to the normal equations
$$
X^\top X \beta = X^\top y
\tag 3
$$
Write $A = X^\top X$ and $b = X^\top y$. A simple example of equation (3) might be
$$
\begin{bmatrix}
1 & 3 \\
3 & 10
\end{bmatrix}
\begin{bmatrix}
\beta_1 \\
\beta_2
\end{bmatrix}
=
\begin{bmatrix}
6 \\
7
\end{bmatrix}
\tag 4
$$
To solve a small system of equations like this, you would simply use Gaussian elimination to get it into row-echelon form, then back-substitute. An alternate way to solve this system would be to invert the $X^\top X$ matrix and multiply it to both sides of the equation. Mathematically, this looks like
$$
\beta = (X^\top X)^{-1} X^\top y
\tag 5
$$

This feels conceptually different to Gaussian elimination, but in fact Gaussian elimination can be thought of as a method to implicitly construct $(X^\top X)^{-1}$. To see this, observe that the first elimination step would be

$$
R_2 \leftarrow R_2 - 3R_1
\tag 6
$$
This is equivalent to multiplying by
$$
E_1 =
\begin{bmatrix}
1 & 0 \\
-3 & 1
\end{bmatrix}
\tag 7
$$
If you continue with more row operations, you keep multiplying by more matrices. Eventually, you get a chain of matrices
$$
E_k E_{k-1} \cdots E_2 E_1 (X^\top X) \beta = E_k E_{k-1} \cdots E_2 E_1 X^\top y
\tag 8
$$
If you stop at row-echelon form, the matrix on the left of $\beta$ is upper triangular. If you keep going until it becomes the identity, the product of all the row-operation matrices is the inverse
$$
E_k E_{k-1} \cdots E_2 E_1 = (X^\top X)^{-1}
\tag 9
$$
## 3. Generalizing the basic case &ndash; LU decomposition

When doing Gaussian elimination, you typically construct an augmented matrix, i.e. the concatenation of $X^\top X$ and $X^\top y$. For the example in equation (4), this would look like
$$
\left[
\begin{array}{cc|c}
1 & 3 & 6 \\
3 & 10 & 7
\end{array}
\right]
$$
A similar method for solving the system of linear equations is LU decomposition. Here, instead of forming an augmented matrix, we decompose $A$ into two matrices, $L$ and $U$, where $A = LU$. The $U$ matrix will look the same as the triangular matrix constructed by Gaussian elimination, i.e. it will be in row echelon form. The $L$ matrix stores the multipliers that were used to get A into row-echelon form.

So to solve $LU\beta = b$, you first solve $Lz = b$ by forward substitution. This gives you the right-hand side for $U\beta = z$, which you can solve by back-substitution.

## 4. Solving for large matrices

Suppose $X$ has $n$ rows and $p$ columns. Forming $X^\top X$ takes $O(np^2)$ operations because each of its $p^2$ entries is a dot product of length $n$. Gaussian elimination then takes $O(p^3)$ operations. To see where the cube comes from, think about the first column of a $100 \times 100$ matrix. Eliminating it means updating roughly $99 \times 99$ entries. The next column costs roughly $98 \times 98$, and so on. Adding up all those squares gives the cubic cost.

There is also a numerical issue. If two predictors are almost the same, it can be hard to tell how much of the fit to attribute to each one. Forming $X^\top X$ makes this worse because it squares the 2-norm condition number of $X$. For example, a condition number of $10^4$ for $X$ becomes $10^8$ for $X^\top X$. Cholesky takes advantage of the structure of the normal equations. QR and SVD work with $X$ directly.

**Cholesky decomposition**

When the columns of $X$ are linearly independent, $X^\top X$ is symmetric positive definite. In that case you can write it as $LL^\top$, where $L$ is lower triangular. This has the same triangular structure as LU, with the second factor given by the transpose of the first. For the matrix in equation (4), the factors are
$$
\begin{bmatrix}
1 & 3 \\
3 & 10
\end{bmatrix}
=
\begin{bmatrix}
1 & 0 \\
3 & 1
\end{bmatrix}
\begin{bmatrix}
1 & 3 \\
0 & 1
\end{bmatrix}
\tag{10}
$$
Start with $L_{11} = \sqrt{1} = 1$. The entry below it is $L_{21} = 3/L_{11} = 3$. Now the bottom-right entry of $LL^\top$ has to be $L_{21}^2 + L_{22}^2 = 10$, so $L_{22} = \sqrt{10 - 9} = 1$. The same idea works for larger matrices, where you subtract the contributions from the columns you have already calculated.

Once you have $L$, you can solve for $\beta$ using forward and back-substitution, as with LU. In my code I use $L$ to construct the inverse in equation (5). Since $L$ is triangular, I can compute $L^{-1}$ by forward substitution, then multiply $(L^{-1})^\top L^{-1}$ to get $(X^\top X)^{-1}$.

**QR decomposition**

A conceptually neat way to construct the QR factors is to use Gram-Schmidt orthogonalization on each of the columns of $X$. Start with the first column and divide through by the column norm. This gives you a unit vector $q_1$. The corresponding value in $R$ is simply the norm of the first column. This goes in $R_{11}$. Multiplying $q_1$ by $R_{11}$ gives you the original first column back when you do $QR$.

For the second column, first work out how much of it points in the direction of $q_1$. If $x_2$ is the original second column, this amount is the dot product $R_{12} = q_1^\top x_2$. Subtract $R_{12}q_1$ from $x_2$ and normalize what is left to get $q_2$. The norm of what was left goes in $R_{22}$. So the second column is reconstructed as
$$
x_2 = R_{12}q_1 + R_{22}q_2
\tag{11}
$$
In my code, each time I get a new column of $Q$, I project each remaining column onto it and subtract that projection. This is called modified Gram-Schmidt. By the end, the columns of $Q$ are orthonormal and $R$ is upper triangular.

Now $X\beta = QR\beta$, which lies in the space spanned by the columns of $Q$. Any part of $y$ perpendicular to those columns is left over whatever value we choose for $\beta$. To fit the part we can change, project $y$ onto the columns of $Q$ and solve
$$
R\beta = Q^\top y
\tag{12}
$$
Since $R$ is upper triangular, this is just back-substitution. If one predictor is an exact combination of the others, one of the columns can have nothing left to normalize. This is where SVD comes in.

**Singular value decomposition (SVD)**

SVD writes $X$ as the product of three matrices
$$
X = U\Sigma V^\top
\tag{13}
$$
The columns of $V$ give directions in the space of the coefficients, and the columns of $U$ give the corresponding directions in the space of the observations. The diagonal entries of $\Sigma$ are the singular values. You can see what a singular value does by multiplying $X$ by the corresponding column $v_i$ of $V$. The result is $Xv_i = \sigma_i u_i$, so $\sigma_i$ tells you how much a change in that coefficient direction affects the fitted values.

In my code I use Jacobi rotations to find these directions. I start with a scaled copy of $X$ and rotate pairs of columns to make their dot product zero. A rotation can change a column that was already orthogonal to another one, so I go through the pairs repeatedly. I apply the same rotations to $V$, which starts as the identity. Once the columns are orthogonal to the desired tolerance, their lengths give the singular values after undoing the scaling. Dividing the nonzero columns by their lengths gives the corresponding columns of $U$.

To solve for $\beta$, first take the dot product of $y$ with each column $u_i$. Then divide by $\sigma_i$ and multiply by $v_i$ to turn it back into a contribution to the coefficients
$$
\beta = \sum_{\sigma_i > 0} \frac{u_i^\top y}{\sigma_i} v_i
\tag{14}
$$
In practice, the code treats sufficiently small singular values as zero. A direction with a zero singular value has no effect on the fitted values, so setting its coefficient to zero gives the solution with the smallest norm. For example, if two columns of $X$ are identical, the fit only depends on the sum of their coefficients. If that sum has to be 4, the smallest-norm choice is 2 for each coefficient.
