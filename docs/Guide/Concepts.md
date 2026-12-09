# Core Concepts

`ezp` intentionally exposes a small vocabulary.
This page explains the types, wrappers, process grids, return values and lifetime rules that are shared by all
solvers. Per-solver pages document the remaining details.

## Data Types

All solvers are templated on a scalar type and an index type.
The scalar type is one of the four `DSZC` precisions:

| Letter | C++ type                | Description               |
|:------:|-------------------------|---------------------------|
| `D`    | `double`                | double precision          |
| `S`    | `float`                 | single precision          |
| `Z`    | `ezp::complex16`        | double-precision complex  |
| `C`    | `ezp::complex8`         | single-precision complex  |

`ezp::complex8` and `ezp::complex16` are aliases for `std::complex<float>` and `std::complex<double>`.
The matrix data type must match the solver's scalar type exactly.

The index type must be either `std::int32_t` or `std::int64_t`.
`ezp::int_t` is the index type selected by the build:

| Configuration                  | `ezp::int_t`   |
|--------------------------------|----------------|
| Default                        | `std::int32_t` |
| `-DEZP_USE_64BIT_INT=ON`       | `std::int64_t` |
| Macro `EZP_INT64`              | `std::int64_t` |

Use `ezp::int_t` in application code, including calls to `get_env<IT>()` and `indexer`, so that the same source
works in 32-bit and 64-bit builds.
All dense solvers, `PARDISO`, and `Lis` follow `ezp::int_t`.
`MUMPS` is restricted to `std::int32_t`, and using `ezp::int_t` in a 64-bit build is rejected at compile time.

## Matrix Wrappers

The solvers accept lightweight, non-owning wrappers around contiguous storage.
The wrappers are also the simplest way to describe the dimensions and layout of a matrix.

### Dense Matrices

| Wrapper                              | Fields                                            | Used by                         |
|--------------------------------------|---------------------------------------------------|---------------------------------|
| `full_mat<DT, IT>`                   | `n_rows`, `n_cols`, `data`                        | `pgesv`, `pgesvx`, `pposv`, `pposvx` |
| `band_mat<DT, IT>`                   | `n_rows`, `n_cols`, `kl`, `ku`, `data`            | `pgbsv`, `pdbsv`                |
| `band_symm_mat<DT, IT>`              | `n_rows`, `n_cols`, `klu`, `data`                 | `ppbsv`                          |

All dense wrappers store the matrix in column-major order, matching `ScaLAPACK`.
The band wrappers additionally describe the number of sub-diagonals (`kl`), super-diagonals (`ku`), or the
half-bandwidth (`klu`) of a symmetric band matrix.
Use the nested `indexer` of the corresponding solver to compute offsets instead of hard-coding the `ScaLAPACK`
band layout.

Every dense wrapper derives from `base_mat`, which stores the dimensions, the data pointer and a `distributed` flag.
Leave the flag at its default `false` for the usual root-only layout.
The flag is only meaningful for callers that already hold a matrix distributed in the solver's internal block
layout.

### Sparse Matrices

| Wrapper                        | Format                        | Used by              |
|--------------------------------|-------------------------------|----------------------|
| `sparse_coo_mat<DT, IT>`       | coordinate list, one-based    | `mumps`              |
| `sparse_csr_mat<DT, IT>`       | compressed sparse row        | `pardiso`, `lis`     |

For the matrix layout, `sparse_csr_mat` has two main constructors.

1. The five-argument form `{n, nnz, row_ptr, col_idx, data}` describes a centralized matrix and sets
   `n_local = n`.
2. The six-argument form `{n, n_local, nnz, row_ptr, col_idx, data}` describes one contiguous row block owned by
   the calling process. Column indices remain global, and the blocks must appear in rank order.

`sparse_csr_mat` can also be constructed from a `sparse_coo_mat`; duplicate entries are summed and the result is
sorted. The conversion takes a flag that states whether the input uses one-based indexing, and an optional flag
that forces explicit diagonal entries.

The sparse wrappers are concrete types rather than concepts, so custom CSR/COO containers are not accepted by the
sparse solvers. Custom classes are supported by the dense solvers; see [Custom matrix classes](Custom.md).

## Process Grids

Dense solvers run on a `BLACS` process grid.

- `pgesv`, `pgesvx`, `pposv`, and `pposvx` use a two-dimensional grid.
- `pgbsv`, `pdbsv`, and `ppbsv` use a one-dimensional grid.

For a two-dimensional solver, the constructor can take the number of grid rows and columns.

```cpp
auto solver = pgesv<double, int_t, 'R'>(np_row, np_col);
```

If they are omitted, the library chooses a grid that is as square as possible.

```cpp
auto solver = pgesv<double, int_t, 'R'>();
```

The grid order is selected by the last template argument: `'R'` for row-major and `'C'` for column-major.
Both orders are available for every two-dimensional solver.
The one-dimensional band solvers take a single argument, the number of processes in the grid, and default to the
size of the `BLACS` environment.

The `BLACS` environment itself is managed automatically; see [MPI environment management](MPI.md).

## Root-Only Storage

The usual calling convention is that the root process (rank 0) owns the complete input.

- `A` and `B` are populated on the root process.
- Other processes pass the same dimensions but an empty container or a `nullptr` data pointer.
- The solver distributes the data, solves the system, and gathers the result back to the root process.
- For dense solvers and `Lis`/`PARDISO`, `B` is overwritten with the solution.
- `MUMPS` also writes the solution into the `B` storage on the host process.

The dimensions must be valid and identical on every process.
Only the storage itself is root-local.

Distributed sparse input is an explicit opt-in: select
`ezp::distribution_category::distributed_matrix` for `MUMPS`/`PARDISO`, or supply the six-argument
`sparse_csr_mat` to `Lis`.
The right-hand side and the solution remain centralized on the root/master process in all cases.

## Return Values

`solve` returns an integer status.

- `0` means success.
- A negative value usually indicates an invalid argument, such as inconsistent dimensions.
- A positive value is solver-specific. For dense solvers it follows the `ScaLAPACK` convention: a positive `info`
  reports the first pivot that was exactly zero, which means the matrix is singular.
- `MUMPS` reports a negative `infog[0]` as `-1`, `Lis` returns the `LIS` error code, and `PARDISO` returns the
  `MKL` error code through its `error` output.

Always check the status before reading the solution or the determinant.

```cpp
const auto info = solver.solve({N, N, A.data()}, {N, NRHS, B.data()});
if(0 != info) return info;
```

The same `info` is returned on every process.

## Factorization Reuse

The simple drivers retain their factorization inside the solver object:

- `pgesv`, `pposv`, `pgbsv`, `pdbsv`, and `ppbsv` keep the dense factorization;
- `pardiso` and `mumps` keep the sparse factorization;
- `lis` keeps the assembled matrix and the solver options, but still runs the iterative method for each new
  right-hand side.

After a successful `solve(A, B)`, a new right-hand side can be solved without distributing and assembling `A`
again.

```cpp
solver.solve({N, N, A.data()}, {N, NRHS, B.data()}); // assemble/factorize and solve
solver.solve({N, NRHS, B2.data()});                 // reuse the stored state
```

The expert drivers `pgesvx` and `pposvx` do **not** support reuse; their `solve(full_mat&&)` overload throws
`std::runtime_error`.
Calling `solve(A, B)` again with a new matrix discards the old factorization for every solver.

The sparse solvers keep their symbolic/factorization state in the solver object, so keep the object alive for as
long as it is reused.

## Determinants

The dense solvers expose a `det()` method that uses the stored factorization.
The factorization must have been computed by a successful `solve` call first; otherwise `det()` returns zero.

```cpp
const auto info = solver.solve({N, N, A.data()}, {N, NRHS, B.data()});
const auto determinant = solver.det();
```

`det()` returns the determinant on every process.
`sign_det()` is available for real scalar types and returns `1`, `-1`, or `0`.

Two details are solver-specific:

- `pgesv` additionally provides `det(full_mat&& A)`. This overload gathers the distributed factors into `A` and
  computes the determinant on the root process, so the returned value is only meaningful on the root process.
  Prefer the no-argument `det()`, which returns the same value on every process.
- `MUMPS` only computes the determinant when it is enabled with `icntl_determinant_computation(1)`.
  The result is then available through `det()` and `sign_det()` on the host process.

The expert drivers `pgesvx` and `pposvx` correct the determinant for the row and column scaling factors when
equilibration is active.
The band solvers account for their pivoting strategy as documented on their solver pages.
