#include <Accelerate/Accelerate.h>

int solve_free(int n, long *offset, int *row, double *values, int count, double *rhs) {
    SparseAttributes_t attr = {.kind=SparseSymmetric, .triangle=SparseLowerTriangle};
    SparseMatrix_Double matrix = {{n, n, offset, row, attr, 1}, values};
    SparseOpaqueFactorization_Double factor = SparseFactor(SparseFactorizationCholesky, matrix);
    int status = factor.status;
    if (status == SparseStatusOK) {
        DenseMatrix_Double b = {n, count, n, {0}, rhs};
        SparseSolve(factor, b);
    }
    SparseCleanup(factor);
    return status;
}
