# pardiso

**Header:** [`ezp/pardiso.hpp`](https://github.com/TLCFEM/ezp/blob/master/ezp/pardiso.hpp) ·
**Examples:** [`example.pardiso.cpp`](https://github.com/TLCFEM/ezp/blob/master/examples/example.pardiso.cpp),
[`example.pardiso.coo.cpp`](https://github.com/TLCFEM/ezp/blob/master/examples/example.pardiso.coo.cpp),
[`example.pardiso.distributed.cpp`](https://github.com/TLCFEM/ezp/blob/master/examples/example.pardiso.distributed.cpp)

The `pardiso` solver supports the following input types.

- data type: DSZC
- index type: `std::int32_t`, `std::int64_t`

`pardiso` wraps the Intel MKL Cluster Sparse Solver.
It requires the macro `EZP_MKL` to be defined.
The macro is set automatically when MKL is detected at configuration time.

## Constructor

```cpp
auto solver = ezp::pardiso<double, ezp::int_t>(
    ezp::matrix_type::real_and_nonsymmetric,
    ezp::message_level::no_output
);
```

The third template argument selects the matrix distribution and defaults to `ezp::distribution_category::centralized`.
Use `ezp::distribution_category::distributed_matrix` to store the matrix row-wise across MPI processes.

```cpp
auto solver = ezp::pardiso<double, ezp::int_t, ezp::distribution_category::distributed_matrix>(
    ezp::matrix_type::real_and_nonsymmetric,
    ezp::message_level::no_output
);
```

The `matrix_type` enum specifies the structure of the matrix.
The available values are:

| Enum | Description |
|------|-------------|
| `real_and_structurally_symmetric` | Structurally symmetric |
| `real_and_symmetric_positive_definite` | Symmetric positive definite |
| `real_and_symmetric_indefinite` | Symmetric indefinite |
| `real_and_nonsymmetric` | General non-symmetric |
| `complex_and_hermitian_positive_definite` | Hermitian positive definite |
| `complex_and_hermitian_indefinite` | Hermitian indefinite |
| `complex_and_structurally_symmetric` | Structurally symmetric complex |
| `complex_and_symmetric` | Symmetric complex |
| `complex_and_nonsymmetric` | General complex non-symmetric |

The matrix type must match the data type of the solver.
The `message_level` enum controls the solver output: `no_output` or `print_statistical_information`.

## Input Format

The matrix $A$ must be provided as a `sparse_csr_mat` with **one-based** indexing by default.
For a centralized matrix the required fields are:

- `n` — the number of rows (and columns);
- `nnz` — the number of non-zero entries;
- `row_ptr` — an array of length `n + 1` with one-based row pointers;
- `col_idx` — an array of length `nnz` with one-based column indices;
- `data` — an array of length `nnz` holding the values.

The right-hand side $B$ is a dense `full_mat` with `n_rows = N` and `n_cols = NRHS`.
Zero-based indexing can be enabled with `iparm_zero_based_indexing` or the `--zero-based-indexing` option.

## Distributed Matrix Input

Set the third template argument to `distribution_category::distributed_matrix` to store the matrix row-wise across the MPI processes.
Each process provides its local row block:

```cpp
using solver_t = ezp::pardiso<double, ezp::int_t, ezp::distribution_category::distributed_matrix>;

solver_t solver(ezp::matrix_type::real_and_nonsymmetric);

// n is the global size, local_n is the number of rows owned by this process.
solver.solve(
    ezp::sparse_csr_mat<double, ezp::int_t>{N, local_n, local_n_nnz, row_ptr, col_idx, data},
    {N, NRHS, b.data()}
);
```

Here `row_ptr` has length `local_n + 1` and is local to the process, while `col_idx` contains global column indices.
The local blocks must cover every global row exactly once.
If `n_local` is used, the blocks are expected in rank order.
Alternatively, the global bounds can be set explicitly:

```cpp
// inclusive bounds in the currently selected indexing
solver.iparm_input_domain(begin + 1, begin + local_n);
```

The bounds follow the indexing selected by `iparm_zero_based_indexing`.
When the bounds are set explicitly, the `n_local` field is not used to determine the domain.

The right-hand side and the solution are stored on the master process.
`solve` distributes the right-hand side internally because MKL requires local right-hand side rows for distributed input.
Non-master processes pass an empty buffer (null pointer) for $B$.

Only `iparm[39] = 1` is exposed.
The default `distribution_category::centralized` corresponds to `iparm[39] = 0`.
The MKL modes `iparm[39] = 2` and `iparm[39] = 3` are not wrapped.

## COO-to-CSR Conversion

A matrix available in COO format can be converted to CSR automatically.
Pass `true` for one-based indexing.

```cpp
const ezp::sparse_coo_mat coo{N, N, ia.data(), ja.data(), a.data()};
solver.solve(ezp::sparse_csr_mat<double, ezp::int_t>{coo, true}, {N, NRHS, b.data()});
```

## Usage Example

```cpp
#include <ezp/pardiso.hpp>

auto solver = ezp::pardiso<double, ezp::int_t>(
    ezp::matrix_type::real_and_nonsymmetric,
    ezp::message_level::no_output
);

ezp::int_t N = 10, NRHS = 1;
std::vector<ezp::int_t> ia, ja;
std::vector<double> a, b;

// populate one-based CSR diagonal matrix on root process
if(0 == mpl::environment::comm_world().rank()) {
    ia.resize(N + 1);  ja.resize(N);  a.resize(N);  b.resize(N * NRHS);
    for(auto i = 0; i < N; i++) { ia[i] = ja[i] = static_cast<ezp::int_t>(a[i] = i + 1); }
    ia[N] = N + 1;
    std::ranges::fill(b, 1.);
}

const auto info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});
```

The factorization is retained internally.
A subsequent call to `solve` with a new right-hand side reuses it.

## Solver Options

There are two ways to configure the solver.

### Member Methods

The `operator()` operator provides access to the `iparm` array.
Explicitly named member methods give the same functionality.

```cpp
solver(26) = 1;
solver.iparm_matrix_checker(1);
```

The explicit methods can be chained.

```cpp
solver.iparm_matrix_checker(1).iparm_iterative_refinement(2);
```

### Verbose String Arguments

The `pardiso.parser.hpp` header provides a parsing function.
Parameters can be set through a string.

```cpp
#include <ezp/pardiso.parser.hpp>

pardiso_set("--matrix-checker 1 --iterative-refinement 2", solver);
```

The available options are listed below.

```text
Usage: [--default-value INT] [--reducing-ordering INT] [--user-permutation INT] [--iterative-refinement INT] [--pivoting-perturbation INT] [--scaling INT] [--transpose-matrix INT] [--weighted-matching INT] [--nnz-factor INT] [--pivoting-type INT] [--matrix-checker INT] [--partial-solve INT] [--zero-based-indexing INT] [--schur-complement INT] [--out-of-core INT]

Optional arguments:
  --default-value INT          [0] Use default values. [default: 0]
  --reducing-ordering INT      [1] Fill-in reducing ordering for the input matrix. [default: 2]
  --user-permutation INT       [4] User permutation. [default: 0]
  --iterative-refinement INT   [7] Iterative refinement step. [default: 0]
  --pivoting-perturbation INT  [9] Pivoting perturbation.
  --scaling INT                [10] Scaling vectors. [default: 1]
  --transpose-matrix INT       [11] Solve with transposed or conjugate transposed matrix A. [default: 0]
  --weighted-matching INT      [12] Improved accuracy using (non-)symmetric weighted matching. [default: 1]
  --nnz-factor INT             [17] Report the number of non-zero elements in the factors. [default: -1]
  --pivoting-type INT          [20] Pivoting for symmetric indefinite matrices. [default: 1]
  --matrix-checker INT         [26] Matrix checker. [default: 0]
  --partial-solve INT          [30] Partial solve and computing selected components of the solution vectors. [default: 0]
  --zero-based-indexing INT    [34] One- or zero-based indexing of columns and rows. [default: 0]
  --schur-complement INT       [35] Schur complement matrix computation control. [default: 0]
  --out-of-core INT            [59] Solver mode. [default: 0]
```
