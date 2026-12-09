# Drop-in Usage

`ezp` is a header-only library: there is no library target to build, install, or link against beyond the usual
`MPI`, `LAPACK`/`BLAS`, and `ScaLAPACK` dependencies.
Drop the headers on the include path, include the solver you need, and call `solve`.

## Obtaining the Headers

The `master` branch also contains the development infrastructure (tests, CI configuration, standalone runners).
The `lite-lib` branch keeps only what is needed to consume the library.

```bash
git clone --recursive --branch lite-lib https://github.com/TLCFEM/ezp.git
```

The `mpl` submodule must be checked out as well; the `--recursive` flag takes care of it.
See the [compilation guide](../Intro/Compilation.md) for the `MPI`, `LAPACK`/`BLAS`, and `ScaLAPACK` requirements.

## Including the Library

Each solver has its own header, such as `ezp/pgesv.hpp`.
Three umbrella headers are also provided:

| Header            | Contents                                                       |
|-------------------|----------------------------------------------------------------|
| `ezp/ezp.dense`   | all dense (`ScaLAPACK`) solvers                                |
| `ezp/ezp.sparse`  | all sparse solver wrappers (`MUMPS`, `Lis`, `PARDISO`)         |
| `ezp/ezp`         | everything                                                     |

Prefer the narrowest header that provides the solver you use.
In particular, include a specific sparse header when only one sparse backend is enabled in the build.

## A Complete Example

The following program is the `pgesv` example shipped with the project.
It prepares a small diagonal system on the root process, solves it on a two-dimensional process grid, and computes
the determinant from the stored factorization.

```cpp title="examples/example.pgesv.cpp"
--8<--
./examples/example.pgesv.cpp:27:78
--8<--
```

The important points are:

1. `get_env<int_t>()` returns the global environment; the underlying `MPI`/`BLACS` environment is initialised
   automatically. `rank()` identifies the root process.
2. `A` and `B` are populated on the root process only. On all other processes the vectors stay empty and their
   `data()` pointer is `nullptr`. The dimensions must nevertheless be the same on every process.
3. The nested `indexer` converts logical $(i, j)$ indices to the column-major offset expected by `ScaLAPACK`.
   It is a convenience for building the root-side matrix, not a requirement.
4. `par_dgesv<int_t>()` uses the default rectangular process grid. Passing `np_row` and `np_col` to the constructor
   selects a specific grid; see [core concepts](Concepts.md#process-grids).
5. `solve` scatters `A` and `B`, factorises and solves on the distributed grid, and gathers the solution back into
   `B` on the root process. Its return value is the solver status: `0` means success.
6. `det` reuses the stored factorization. It must only be called after a successful `solve`.

The `B` vector is overwritten with the solution.
On the root process, and when `info == 0`, it now contains $X$.

## Compiling

Because `ezp` is header-only, the compiler only needs both include directories and the usual link libraries.
The exact library names depend on the installation.
With an `MPI` compiler wrapper and a system `ScaLAPACK`/`LAPACK`/`BLAS` stack, a typical command is

```bash
mpicxx -std=c++20 \
       -I/path/to/ezp -I/path/to/ezp/mpl \
       example.pgesv.cpp -o example.pgesv \
       -lscalapack -llapack -lblas
```

The program is started like any other `MPI` application.

```bash
mpirun -n 2 ./example.pgesv
```

With Intel® oneMKL, link against the `MKL` interface and `ScaLAPACK` instead of the system libraries.
The `EZP_MKL` macro is then defined automatically and `PARDISO` becomes available; see the
[compilation guide](../Intro/Compilation.md) for the supported setups.

## Next Steps

- [Core concepts](Concepts.md) explains data types, matrix wrappers, process grids, return codes and determinants.
- [Custom matrix classes](Custom.md) shows how to pass your own storage to the dense solvers.
- [MPI environment management](MPI.md) covers initialisation and finalisation when `MPI` is shared with other libraries.
- [Standalone solvers](Standalone.md) describes the `MPI_Comm_spawn`-based executables.
- Per-solver references live under [Dense](../Solvers/Dense/pgesv.md) and [Sparse](../Solvers/Sparse/mumps.md).
