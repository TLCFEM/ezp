# MPI Environment Management

## Initialisation

It is **not** required to initialise the `MPI` environment with `MPI_Init` or the `BLACS` environment with
`blacs_gridinit`.
All of these operations are performed automatically through [RAII](https://en.cppreference.com/w/cpp/language/raii)
the first time an environment object is needed.

The global environment is a singleton obtained from `get_env<IT>()`.
Use it to query the rank and size of the current `BLACS` environment.

```cpp
const auto& env = ezp::get_env<ezp::int_t>();

if(0 == env.rank()) {
    // the root process owns the input matrices
}

const auto size = env.size();
```

Use the same index type as the solvers, normally `ezp::int_t`.
Mixing `get_env<int>()` with a solver compiled for 64-bit indices creates a second, differently typed environment
and should be avoided.

## Finalisation

Finalisation is more involved.
When several `MPI`-based libraries are used together, each may manage its own initialisation and finalisation.
It then matters who finalises the `MPI` resources and in what order.
With RAII there is no reliable way to enforce an order that guarantees, for example, `blacs_exit` runs before
`MPI_Finalize`.

It is, however, possible to tell `ezp` not to finalise `MPI`.
Call the following function anywhere in the application before the environment is destroyed.

```cpp
ezp::blacs_env<ezp::int_t>::do_not_manage_mpi();
```

Once this is called, `ezp` remembers the setting.
On destruction it calls `blacs_exit(1)` instead of `blacs_exit(0)`.
The latter releases the `BLACS` resources and also calls `MPI_Finalize`, whereas the former only releases the
resources.
You are then responsible for calling `MPI_Finalize`, or for letting another library finalise the `MPI` environment.

This is the mechanism used by the [standalone solvers](Standalone.md), where `mpl` owns the `MPI` lifecycle.
