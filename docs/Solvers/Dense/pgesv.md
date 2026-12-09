# pgesv

**Header:** [`ezp/pgesv.hpp`](https://github.com/TLCFEM/ezp/blob/master/ezp/pgesv.hpp) ·
**Example:** [`examples/example.pgesv.cpp`](https://github.com/TLCFEM/ezp/blob/master/examples/example.pgesv.cpp)

The `pgesv` solver supports the following input types.

- data type: DSZC
- index type: `std::int32_t`, `std::int64_t`

`pgesv` solves a square system `A * X = B` using LU decomposition with partial pivoting.
The matrix `A` of size $N$ is stored in a memory block of size $N^2$.

## Type Aliases

For convenience, the following type aliases are provided.
The index type is always required, and `'R'` is the default grid order.

```cpp
par_dgesv<IT>     // double precision, row-major grid
par_sgesv<IT>     // single precision, row-major grid
par_zgesv<IT>     // double-precision complex, row-major grid
par_cgesv<IT>     // single-precision complex, row-major grid
par_dgesv_c<IT>   // double precision, column-major grid
par_sgesv_c<IT>   // single precision, column-major grid
par_zgesv_c<IT>   // double-precision complex, column-major grid
par_cgesv_c<IT>   // single-precision complex, column-major grid
```

For example, `par_dgesv<ezp::int_t>` is equivalent to `pgesv<double, ezp::int_t, 'R'>`.
Use `ezp::int_t` to keep the application compatible with both 32-bit and 64-bit builds.

## Constructor

The solver takes three template arguments.

1. data type, e.g., `double`, `float`, `std::complex<double>`, `std::complex<float>`;
2. index type, e.g., `std::int32_t`, `std::int64_t`;
3. process grid order, `R` or `C`.

The solver uses a 2D process grid.
The grid order can be either `R`ow major or `C`olumn major.
With `np_row` and `np_col` denoting the numbers of rows and columns of the process grid, a solver is constructed as follows.

```cpp
auto solver = pgesv<double, ezp::int_t, 'R'>(np_row, np_col);
```

The library can also determine the grid dimensions automatically.

```cpp
auto solver = pgesv<double, ezp::int_t, 'R'>();
```

## Indexer

A nested `indexer` helper converts logical 2D indices into the 1D column-major offsets required by `ScaLAPACK`'s
Fortran-order storage.

```cpp
const auto IDX = par_dgesv<ezp::int_t>::indexer{N};
// A[IDX(i, j)] accesses row i, column j of an N x N column-major matrix
```

## Solving

Prepare matrices $A$ and $B$ on the root process in whatever form is convenient.
The two matrices must be wrapped into `template<data_t DT, index_t IT> struct full_mat` objects, which require

1. the number of rows of the matrix, `n_rows`;
2. the number of columns of the matrix, `n_cols`;
3. a pointer to the data, `data`.

Then call the solver.

```cpp
constexpr auto N = 6, NRHS = 2;
// storage for the matrices A and B
std::vector<double> A, B;
// ...
// ... storage is populated by some utility on the root process
// ...
const auto info = solver.solve({N, N, A.data()}, {N, NRHS, B.data()});
```

The factorization is stored internally as long as the solver object stays alive.
A second solve reuses the stored factorization.

```cpp
const auto info = solver.solve({N, NRHS, B.data()});
```

Calling `solve(full_mat<DT, IT>&& A, full_mat<DT, IT>&& B)` again clears the previous factorization automatically.
On return, `B` is replaced by the solution.
In the example above, `std::vector<double> B` then contains the solution.

`solve` returns `0` on success.
A negative value reports an invalid argument, while a positive value reports the pivot that was exactly zero
during factorization, which means that `A` is singular.

## Determinant

`pgesv` provides two ways to compute the determinant.
The no-argument overload uses the stored LU factorization and returns the result on every process.

```cpp
const auto info = solver.solve({N, N, A.data()}, {N, NRHS, B.data()});
const auto determinant = solver.det();
```

The factorization must have been performed by a successful `solve` call.
`sign_det()` is available for real data types and returns `1`, `-1`, or `0`.

An overload that takes the matrix wrapper also exists.

```cpp
const auto determinant = solver.det({N, N, A.data()});
```

It gathers the distributed factors into `A` and computes the determinant on the root process, so the returned value
is only meaningful on the root process.
The gathered factors overwrite the root-side storage of `A`.
Prefer the no-argument overload, which uses the same factorization and returns the determinant on every process.
