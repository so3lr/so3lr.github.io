# CPU engine

`--engine cpu` runs SO3LR's molecular dynamics and geometry optimization on CPUs, with
hand-written C++ kernels (OpenMP + AVX2 on Linux x86-64; native thread pool + ARM NEON/SME2 on
Apple Silicon) that JAX calls through XLA's FFI. It computes the same energy and
forces as the [other engines](md.md#md-engines): in `float64` it matches the neighbour-list
engine to rounding, and in `float32` its multi-threaded results repeat bit for bit across thread counts.

Use it on machines without a GPU. On one CPU node, `so3lr-tauri-m` runs
1,536 atoms of water 63× faster than `--engine standard`, and takes 2.6 to 1.4 µs per atom and
MD step from 12,288 to 1.5 million atoms.

## Running it

Add `--engine cpu` to `so3lr nve`, `nvt`, `nvt-langevin`, `npt` or `opt`, or set `engine: cpu` in a
[settings file](settings.md):

```shell
so3lr nvt --input box.xyz --temperature 300 --md-cycles 100 --md-steps 100 --engine cpu
so3lr opt --input molecule.xyz --lr-cutoff 100 --engine cpu
```

`--engine auto` never picks the CPU engine. When it could have run a request on a machine without
a GPU, the log says so:

```text
Engine: --engine cpu would run this on the CPU engine (C++ kernels: on a CPU-only node usually much faster than the neighbour-list potential)
```

From Python, use [`So3lrEngine`](../reference/api.md#so3lrengine):

```python
from ase.io import read
from so3lr import So3lrEngine

atoms = read("box.xyz")
engine = So3lrEngine(atoms.numbers, model="so3lr-tauri-m", engine="cpu", lr_cutoff=10.0,
                     kspace_electrostatics="p3m", kspace_dispersion="pme")
energy, forces = engine(atoms.positions, atoms.cell[:])
```

Build the engine before anything else in the process computes with JAX, or set
`MALLOC_ARENA_MAX=1` before Python starts. On a machine with a GPU, also set
`JAX_PLATFORMS=cpu`. The command line does both for you.

The first run compiles the kernels with the system's C++ compiler. This takes about half a minute
per model on a many-core node and a few minutes on a few cores, once. The library is cached in
`~/.cache/so3lr/flash_cpu` (`SO3LR_CPU_CACHE`). On Linux, the kernels need C++17 with OpenMP and
GCC 11 or newer (`SO3LR_CXX` picks the compiler). On macOS / Apple Silicon, stock Apple Clang builds
them with a native C++ thread pool, ARM NEON vectorization, and (on SME2-capable chips) SME2 matrix
acceleration — no Homebrew or external OpenMP library is needed.

### What it runs

- NVE, NVT (Nosé–Hoover chain and Langevin), isotropic and semi-isotropic NPT, fixed atoms and
  FIRE, through the same driver as the [flash engine](md.md#md-engines): the same integrators,
  logs, trajectories and restart files.
- Orthorhombic boxes at least twice the larger cutoff across, or no box. With the
  [long-range defaults](cli.md#long-range-defaults), a box under 20 Å gets a cutoff that fits it.
  Under NPT, a box that shrinks below the limit stops the run after writing a restart file.
- Long range in real space, PME, or 4-node P3M.

It does not run Ewald, observables, enhanced sampling, the cylinder restraint,
`--flash-devices` above 1, `--verlet-skin`, `--respa-lr`, `so3lr eval`, `tune-ewald` or `So3lrCalculator`. Outside what it runs,
`--engine cpu` stops with the reason before building anything. It never falls back to another
engine.

## Threads and memory

- **Threads.** The kernels use one thread per physical core of the CPUs the process may run on,
  and at most one per 16 atoms. From 65,536 atoms they use every CPU, both hardware threads of a
  core. The threads are pinned.
- **Sockets.** On a node with several sockets, below 65,536 atoms, the engine times one socket
  against all of them during the first few calls, and keeps the faster.
- **Shared nodes.** On a node shared with other jobs, set `SO3LR_CPU_THREADS` to your share of
  the cores. Teams are then left unpinned.
- **NUMA.** Where a socket spans four or more NUMA nodes, the command line interleaves the
  process's memory over them below 32,768 atoms (`SO3LR_CPU_INTERLEAVE=0` turns it off).

## Performance

Liquid water, `so3lr nvt --engine cpu` (`float32` model with a
`float64` MD state, PME electrostatics and dispersion at 10 Å), on one CPU node, µs per atom
and MD step:

| atoms | `so3lr-tauri-s` | `so3lr-tauri-m` | `so3lr-tauri-l` |
|---:|---:|---:|---:|
| 1,536 | 3.1 (4.8 ms) | 4.8 (7.4 ms) | 10.7 (16.4 ms) |
| 12,288 | 1.70 (20.9 ms) | 2.60 (31.9 ms) | 6.12 (75.2 ms) |
| 98,304 | 1.14 (113 ms) | 1.65 (162 ms) | 4.36 (428 ms) |
| 1,536,000 | 0.92 (1.42 s) | 1.35 (2.08 s) | |

Time per step in parentheses; medians of two runs, each over the cycles after the first (at
1,536 atoms, over the last 1,000 of 3,000 steps).

The neighbour-list engine on the same node takes 465 ms per step at 1,536 atoms and 3.2 s at
12,288 atoms with `so3lr-tauri-m`, 63× and 100× the CPU engine's time. On one A100, the
neighbour-list engine took 108 ms per step at 12,288 atoms in the
[preprint's](https://doi.org/10.48550/arXiv.2611.06237) scaling runs, 3.4× this node's time.
On the GPU we measured, flash was faster than this node at every size above, on either kind of
kernels.

## Environment variables

| Variable | Meaning |
|---|---|
| `SO3LR_CPU_THREADS` | Kernel threads (default: the process's physical cores). Below the cores, teams are left unpinned. |
| `SO3LR_CPU_SOCKETS` | `auto` (default: time one socket against all), `rule`, `1` or `all`. |
| `SO3LR_CPU_PIN` | `1` (default), `0` (no pinning) or `compact`. |
| `SO3LR_CPU_INTERLEAVE` | Through the command line where a socket spans four or more NUMA nodes: `auto` (default), `socket`, `all` or `0` (no interleaving). |
| `SO3LR_CXX` | The C++ compiler (default `g++`, then `c++`). |
| `SO3LR_CPU_CACHE` | Where the compiled kernels go (default `~/.cache/so3lr/flash_cpu`). |
| `SO3LR_CPU_COMPILE_CACHE` | A directory for JAX's persistent compilation cache, so a new process starts faster. |
| `SO3LR_CPU_KEEP_MEMORY` | `0` leaves glibc's malloc as it is (default: freed memory is kept, with one arena). |
| `SO3LR_CPU_SME` | `0` / `false` / `off` disables ARMv9 SME2 matrix kernels on SME2-capable Apple Silicon (auto-detected by default). |
| `MALLOC_ARENA_MAX=1` | Needed only where JAX starts before the engine is built from Python. |
| `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT` | `PASSIVE` and `10000` unless set: OpenMP's threads spin briefly, then sleep between calls. |
