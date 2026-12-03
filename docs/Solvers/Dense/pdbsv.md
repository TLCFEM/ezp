# pdbsv

The `pdbsv` solver supports the following input types.

- data type: DSZC
- index type: `std::int32_t`, `std::int64_t`

`pdbsv` solves a square banded system `A * X = B` with bandwidth $KL$, $KU$ using LU decomposition **without** pivoting.
The matrix `A` of size $N$ is stored in a memory block of size $N \times (KL + KU + 1)$.

!!! note
    `pdbsv` does not perform partial pivoting.
    It is faster than `pgbsv` but requires the matrix to be diagonally dominant or positive definite to remain numerically stable.
    Use `pgbsv` for general banded matrices.
    Although `KL = 0` and `KU = 0` are supported, a zero bandwidth triggers an unwanted warning from `ScaLAPACK`.

## Constructor

The solver takes two template arguments.

1. data type, e.g., `double`, `float`, `std::complex<double>`, `std::complex<float>`;
2. index type, e.g., `std::int32_t`, `std::int64_t`.

The solver uses a 1D process grid.
It takes a single argument representing the number of rows in the grid.

```cpp
auto solver = pdbsv<double, int>(np_row);
```

## Indexer

A nested `indexer` converts logical 2D indices $(i, j)$ into the correct 1D offset for the `ScaLAPACK` band storage layout.
See [Fig. 4.9](https://netlib.org/scalapack/slug/node84.html) for the exact storage format.
The leading dimension of the stored matrix is `KL + KU + 1`.

```cpp
const auto IDX = par_ddbsv<int>::indexer{N, KL, KU};
A.resize(N * (KL + KU + 1), 0.);
for(auto I = 0; I < N; ++I) A[IDX(I, I)] = I + 1;
```

## Solving

```cpp
constexpr auto N = 6, NRHS = 2, KL = 1, KU = 2;
// storage for the matrices A and B
std::vector<double> A, B;
// ...
// ... storage is populated by some utility on the root process
// ...
const auto info = solver.solve({N, N, KL, KU, A.data()}, {N, NRHS, B.data()});
```

## Determinant

`pdbsv` provides `det()` and `sign_det()` to compute the determinant from the stored distributed factorization.
The factorization must be performed by a successful call to `solve` first.

```cpp
const auto info = solver.solve({N, N, KL, KU, A.data()}, {N, NRHS, B.data()});
const auto determinant = solver.det();
const auto sign = solver.sign_det(); // only for real data types
```

`p?dbtrf` factors the reordered band matrix as $P A P^T = LU$ without partial pivoting.
Since $\det(P)^2 = 1$ and $\det(L) = 1$, the determinant is the product of the diagonal entries of $U$, which are stored partly in the distributed band matrix and partly in the auxiliary fill-in workspace.
The local products are combined across the process grid, so `det()` returns the same determinant on every process.
`sign_det()` returns `1`, `-1` or `0` for a positive, negative or vanishing determinant and is available only for real data types.
