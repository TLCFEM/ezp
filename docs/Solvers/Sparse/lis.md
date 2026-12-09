# lis

**Header:** [`ezp/lis.hpp`](https://github.com/TLCFEM/ezp/blob/master/ezp/lis.hpp) ·
**Example:** [`examples/example.lis.cpp`](https://github.com/TLCFEM/ezp/blob/master/examples/example.lis.cpp)

The `lis` solver supports the following input types.

- data type: D (`double` only)
- index type: `std::int32_t`, `std::int64_t`

`lis` is an iterative solver from the [Lis library](http://www.ssisc.org/lis/).
The bundled Lis is built with MPI and, when `EZP_ENABLE_OPENMP_LIS` is enabled, OpenMP.
It requires the matrix in **zero-based** CSR (Compressed Sparse Row) format.

## Constructor

The constructor accepts an optional string of solver options (see [Solver Options](#solver-options)).

```cpp
auto solver = lis("-i fgmres -p ilu");
```

## Input Format

The matrix $A$ must be provided as a `sparse_csr_mat` with **zero-based** indexing.
The required fields are:

- `n` — the number of rows (and columns) of the square matrix;
- `n_local` — the number of rows stored on the calling process (see below);
- `nnz` — the number of non-zero entries stored on the calling process;
- `row_ptr` — an array of length `n_local + 1`, where `row_ptr[i]` is the index of the first non-zero entry in local row `i`;
- `col_idx` — an array of length `nnz` holding the column indices of the non-zero entries, using global numbering;
- `data` — an array of length `nnz` holding the values of the non-zero entries.

The right-hand side $B$ is a dense `full_mat` with `n_rows = N` and `n_cols = NRHS`.
Only the root process needs to store the right-hand side; the solver gathers the solution back to the root process.
For centralized input only the root process stores the matrix as well, while for distributed input every process supplies its own row block.

### Centralized Input

The five-argument `sparse_csr_mat` constructor sets `n_local = n`, so the root process may hold the complete matrix while the other processes pass empty buffers.
This is the usual `ezp` convention and is shown in the example below.

### Distributed Input

A matrix can also be supplied as a contiguous row block per process.
In that case every process passes the global number of rows `n`, its own local row count `n_local`, the local `nnz`, and a local CSR block whose column indices use global numbering.
The local row blocks must appear in rank order and together cover all `n` rows.
Use the six-argument `sparse_csr_mat` constructor for this layout:

```cpp
// this process owns n_local consecutive rows
solver.solve({n, n_local, local_nnz, row_ptr, col_idx, data}, {n, NRHS, b_ptr});
```

The right-hand side may still be supplied only on the root process.

## Usage Example

```cpp
#include <ezp/lis.hpp>

using namespace ezp;

ezp::int_t N = 10, NRHS = 1;
std::vector<ezp::int_t> ia, ja;
std::vector<double> a, b;

// populate zero-based CSR diagonal matrix on root process
if(0 == mpl::environment::comm_world().rank()) {
    ia.resize(N + 1);  ja.resize(N);  a.resize(N);  b.resize(N * NRHS);
    for(auto i = 0; i < N; i++) { ia[i] = ja[i] = i; a[i] = i + 1; }
    ia[N] = N;
    std::ranges::fill(b, 1.);
}

auto solver = lis("-print all -p ilu -ilu_fill 1 -i fgmres");
const auto info = solver.solve({N, N, ia.data(), ja.data(), a.data()}, {N, NRHS, b.data()});
```

## Solver Options

Call the `set_option` method to change the solver options after construction.

```cpp
solver.set_option("-i fgmres -p ilu -print 2");
```

All available options are documented in the [official Lis documentation](https://www.ssisc.org/lis/).
Commonly used options include:

| Option | Description |
|--------|-------------|
| `-i <method>` | Iterative solver, e.g., `cg`, `bicgstab`, `gmres`, `fgmres` |
| `-p <precond>` | Preconditioner, e.g., `none`, `ilu`, `ssor` |
| `-ilu_fill <n>` | ILU fill-in level |
| `-maxiter <n>` | Maximum number of iterations |
| `-tol <val>` | Convergence tolerance |
| `-print <level>` | Verbosity level (0 = none, 1 = summary, 2 = iterations) |
