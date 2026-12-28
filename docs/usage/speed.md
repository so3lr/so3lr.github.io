# Speed

SO3LR ships fast engines for both GPUs (**flash**) and CPUs (**`--engine cpu`**),
which compute the same energies and forces as the standard neighbour-list engine.

## Quick recipe

Use the following flags to get the most from SO3LR on GPUs:

```shell
so3lr nvt --input box.xyz --temperature 300 --dt 1.0 --md-cycles 1000 --md-steps 1000 \
    --verlet-skin 0.8 --respa-lr 2
```

- `--verlet-skin 0.8`: caches short-range neighbor lists with exact per-step forces (`nve`, `nvt`, `nvt-langevin`, `npt`).
- `--respa-lr 2`: symplectic r-RESPA, evaluating long-range and k-space forces every 2 steps (`nve`, `nvt`, `nvt-langevin`, and `npt` with `--npt-barostat mc`).
- `--constraints h_bonds_water --hydrogen-mass 4.032 --hydrogen-mass-scope solute --dt 3.0`: 3 fs timesteps on single-GPU Flash (`1.5`–`2.0` fs with `--hydrogen-mass 3.024` alone; see [Larger timesteps](#larger-timesteps)).
- `--flash-devices N`: add to parallelize across `N` GPUs on one node.
- `--model so3lr-tauri-s`: fastest model when speed matters most.

On CPUs (Linux x86-64 or Apple Silicon), use the C++ CPU engine (up to 50× faster):

```shell
so3lr nvt --input box.xyz --temperature 300 --dt 1.0 --md-cycles 1000 --md-steps 1000 \
    --engine cpu
```

## Engines

`so3lr nve`, `nvt`, `nvt-langevin` and `npt` (and `so3lr --settings`) run one of
three engines, which compute the same energy and forces:

- **flash**: fused GPU kernels written in JAX Pallas, with
  [CUDA kernels](#cuda-kernels) in their place on an NVIDIA GPU of compute
  capability 8.0 or newer. In `v0.2.1`, single-GPU CUDA MD on water is
  **3.3–4.3× faster** than `v0.2.0` across `so3lr-tauri-s/m/l` (**~2× faster**
  in `strict` precision) and **~18–20× faster** than `v0.1.0`'s neighbour-list
  MD engine (with `--verlet-skin` and `--respa-lr`). Since then, unrolled
  Nosé–Hoover chains and 32-thread single-GPU PME/P3M spread/gather blocks add
  another **1.1–2.0×** speedup in NVT and NPT below 10,000 atoms. With 40 GB of GPU memory,
  the Pallas kernels run up to 9 million atoms in `minimal` mode (2.7 million
  in `fast` / `default`).
- **cpu**: the [CPU engine](#cpu-engine), hand-written C++ kernels behind the
  same driver as flash, for machines without a GPU.
- **standard**: the jax-md neighbour-list potential, on any JAX backend. It
  does not run `--constraints`, `--npt-barostat mc`, `--verlet-skin` or
  `--respa-lr` above 1.

With `--engine auto` (the default), SO3LR runs flash whenever it supports the
other settings, and the neighbour-list engine otherwise. It never picks the CPU
engine. The log names the engine and the reason:

```text
Engine: flash (auto)
Engine: neighbour-list potential (flash cannot: it has no observables)
Engine: neighbour-list potential (--engine standard)
Engine: CPU (--engine cpu)
```

`--engine flash`, `standard` or `cpu` forces one of them. Forcing flash or the
CPU engine on a run it cannot do raises an error instead of falling back. Under
`auto`, SO3LR also falls back when flash fails to start, for example with too
little memory.

## GPU (Flash engine) { #gpu-flash-engine }

### When flash runs

Flash runs only when all of the following hold:

| | Requirement |
|---|---|
| Device | An NVIDIA GPU with compute capability 8.0 or newer, or an AMD MI355X with the `XLA_FLAGS` setting below |
| Model | `so3lr-tauri-s/m/l` (both releases) or the legacy `so3lr` |
| Box | No box (an isolated molecule), or a periodic cell of any shape whose widths the long range reaches across in at most 16 grid cells: every box down to about 1 Å at `lr_cutoff` 12 Å (see [Box size and cell shape](md.md#box-size)). `--flash-devices > 1`, enhanced sampling, `--constraints`, `--npt-barostat mc`, and `tune-ewald` require an axis-aligned orthorhombic box; `semi-isotropic` NPT requires *a* and *b* in the *xy* plane. |
| Ensemble | `nve`, `nvt`, `nvt-langevin`, or `npt` (isotropic or semi-isotropic) |
| Long range | Real space, PME, or 4-node P3M (the default for periodic electrostatics) |

NPT and k-space need a box. The dispersion tail correction,
`kspace_npt_cycles`, Ewald, non-4-node P3M, and observables run on the
neighbour-list engine, and so do fixed atoms outside the cases in
[Freezing atoms](md.md#freezing-atoms) and enhanced sampling outside the cases
listed in [Enhanced sampling](../advanced/enhanced-sampling.md#engines).

On the MI355X, flash needs XLA's command buffers turned off before JAX starts;
without this setting, `--engine auto` falls back to the neighbour-list engine
and says so:

```shell
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
```

### Flash options

| Flag | Settings key | Default | Meaning |
|---|---|---|---|
| `--engine` | `engine` | `auto` | `auto`, `flash`, `standard` or `cpu`. |
| `--flash-mode` | `flash_mode` | `auto` | Memory/recomputation trade-off: `fast`, `default`, `lean`, `leanest` or `minimal`; `auto` picks the fastest that fits. |
| `--flash-devices` | `flash_devices` | `1` | Run on this many GPUs of one node. |
| `--flash-kernels` | `flash_kernels` | `auto` | `auto`, `pallas` or `cuda`. See [CUDA kernels](#cuda-kernels). |
| `--verlet-skin` | `verlet_skin` | `None` | Exact CUDA Verlet neighbor-list skin in Å (e.g. `0.8`); caches short-range neighbor lists with exact per-step forces. |
| `--respa-lr` | `respa_lr` | `1` | Symplectic r-RESPA interval for long-range and k-space forces (e.g. `2`; requires `md_steps % respa_lr == 0`; `nve`/`nvt`/`nvt-langevin`, and `npt` with `npt_barostat: mc`). |

`--flash-devices N` splits a system across several GPUs of one node using slab
PME and FP16 halo exchanges. `CUDA_VISIBLE_DEVICES` selects the GPUs. Several
GPUs always run the `fast` memory mode. SO3LR raises
`XLA_PYTHON_CLIENT_MEM_FRACTION` to `0.97` (`0.90` with several GPUs) before
JAX starts when flash may run (see
[environment variables](cli.md#environment-variables)).

### Verlet skin and r-RESPA

For maximum periodic MD throughput on GPUs, combine `--verlet-skin` and
`--respa-lr`:

```shell
so3lr nvt --input box.xyz --temperature 300 --dt 1.0 --md-cycles 1000 --md-steps 1000 \
    --verlet-skin 0.8 --respa-lr 2
```

- **`--verlet-skin`** (CUDA Flash engine, `nve`, `nvt`, `nvt-langevin`, and
  `npt`, single- and multi-GPU): caches sorted short-range neighbor lists with
  a buffer skin in Å (recommended: `0.8`) and rebuilds automatically whenever
  `2 * max||ΔR|| + box_drift >= skin`. Per-step forces match a fresh rebuild up
  to floating-point rounding. On one GPU it runs periodic cells of any shape
  whose perpendicular widths are at least `3 * (rc + skin)` (orthorhombic boxes
  with `--flash-devices > 1`), and composes with `--constraints` and
  `--npt-barostat mc`.
- **`--respa-lr`** (Flash GPU engine, `nve`, `nvt`, `nvt-langevin`, and `npt`
  with `--npt-barostat mc`, single- and multi-GPU): single-VJP symplectic
  r-RESPA splitting that evaluates long-range and k-space forces every `N`
  steps (e.g. `2`; requires `--md-steps` divisible by `--respa-lr`). On one GPU
  it runs periodic cells of any shape and composes with `--constraints`. It
  does not apply to `mtk` NPT, because the MTK barostat needs the full virial
  at every step, and is not combined with fixed atoms or enhanced sampling.

### CUDA kernels

On an NVIDIA GPU of compute capability 8.0 or newer, flash runs
`so3lr-tauri-s/m/l` and `so3lr` in `float32` or `mixed` precision on CUDA
kernels in place of the Pallas ones. The attention kernels take the largest
tiles that fit the GPU's shared memory per block. Every model fits at 163 KiB
per block (as on the A100) or more (227 KiB on the H100 and H200). At 99 KiB
per block, `so3lr-tauri-s/m` and `so3lr` fit, but `so3lr-tauri-l` does not and
runs on the Pallas kernels.

With `--flash-mode auto`, the kernels run in the `fast` or the `default`
(staged) memory mode. Where every layer's per-pair data fits in memory, they
keep it from the forward pass for the backward. Where it does not, they make
it again a chunk of rows at a time, which costs 1.5–1.6× per atom and needs
less than half the memory of keeping it. Flash takes the first of
these that fits: the per-pair data kept, then chunks in `fast`, then chunks in
`default`. Where none fits, it runs the Pallas kernels, whose leaner modes
reach further. Several GPUs and
[`FlashDomains`](../reference/api.md#flashdomains) use the CUDA kernels too.

MD of water on one GPU with 227 KiB per block (`so3lr nvt` with the command
line's defaults), the CUDA kernels' speed-up over the Pallas kernels:

| Model | 12,288 atoms | 98,304 atoms | 1.5 million atoms |
|---|---|---|---|
| `so3lr-tauri-s` | 1.9× | 2.6× | 4.4× |
| `so3lr-tauri-m` | 2.0× | 2.7× | 3.1× (in chunks) |
| `so3lr-tauri-l` | 2.4× | 2.5× | 3.7× (in chunks) |

With both in `strict` [precision](#kernel-precision), as `nve` runs, the
speed-up was 1.7–2.0×.

The log names the kernels, their [precision](#kernel-precision) and how they
hold the per-pair data, `per-pair data kept` or `chunks of N rows`, followed by
the memory mode:

```text
Flash: CUDA kernels (fast; per-pair data kept; ~80 KiB/atom)
Flash: 98304 atoms, memory mode fast (jitted), kernel precision fast, ~80.3 KiB/atom at peak
```

Without the `Flash: CUDA kernels (...)` line, the run is on the Pallas
kernels; the terminal display shows which under `Kernels`.

`nvcc` builds the kernels on first use, once per model, GPU architecture,
compiler and JAX version, into `$SO3LR_CUDA_CACHE` (default
`~/.cache/so3lr/flash_cuda`). Where all visible GPUs share one compute
capability, `nvcc` compiles native SASS for that architecture alone (skipping
embedded PTX) and builds the post-processing kernel for the model's feature
width only. It is found through `SO3LR_NVCC`, `CUDA_HOME`,
the `PATH` or `/usr/local/cuda`. With `--flash-kernels auto`, a run that the
kernels do not cover (an AMD or older GPU, tiles that do not fit, another
model, `float64`, a memory mode of the Pallas kernels' own, no `nvcc`, or too
little free memory) uses the Pallas kernels, and the log says why, for
example:

```text
Flash: CUDA kernels not used (nvcc not found (set SO3LR_NVCC or CUDA_HOME)); Pallas kernels
Flash: CUDA kernels not used (the model's kernels need more shared memory per block than this GPU's 99 KiB); Pallas kernels
```

A build that fails logs a warning, `Flash: CUDA kernels not built (...); Pallas
kernels`.

`--flash-kernels cuda` raises instead, and `pallas` never uses the CUDA kernels.

### Kernel precision

In `float32` and `mixed` runs, flash's kernels (CUDA and Pallas) take one of
two precisions. This is separate from the memory modes of `--flash-mode`, one
of which is also called `fast`.

| Precision | Matrix products | Default for |
|---|---|---|
| `strict` | TF32×3, float32 accuracy | `nve`, `opt`, `eval`, `tune-ewald`, `FlashCalculator`, and every `float64` run |
| `fast` | Mixed FP16 tensor-core attention, mixed-FP16 radial tables, and fused FP16×3 per-atom blocks with FP32 pair scalars | `nvt`, `nvt-langevin` and `npt` |

On the CUDA kernels, `fast` MD steps were 1.1–1.5× faster than `strict`
(water, as above; the most for `so3lr-tauri-l`). On the Pallas kernels, the two
ran at the same speed, within 6 %. In the
tests of this change, on a charged, solvated peptide with NaCl, `fast` energies
stayed within 0.11 meV/atom of `float64` and forces within 2.2×10⁻³ eV/Å (rms),
against 0.0013 meV/atom and 4×10⁻⁵ eV/Å for `strict`. Over 1 ns of NVE water at
0.5 fs, `fast` on the CUDA kernels drifted by 0.11–0.17 meV/atom/ns, and
`strict` by at most 0.004.

`SO3LR_FLASH_PRECISION=fast` or `strict` sets the precision of both kernel
families, and `SO3LR_CUDA_PRECISION` or `SO3LR_PALLAS_PRECISION` that of one,
for example `SO3LR_FLASH_PRECISION=strict` for `nvt` with the tightest forces.
In either precision, repeated runs agree to float32 rounding but not bit for
bit, since several kernels sum with atomic additions.

## CPU (`--engine cpu`) { #cpu-engine }

`--engine cpu` runs SO3LR's molecular dynamics and geometry optimization on CPUs, with
hand-written C++ kernels (OpenMP + AVX2 on Linux x86-64; native thread pool + ARM NEON/SME2 on
Apple Silicon) that JAX calls through XLA's FFI. It computes the same energy and
forces as the [other engines](#engines): in `float64` it matches the neighbour-list
engine to rounding, and in `float32` its multi-threaded results repeat bit for bit across thread counts.

Use it on machines without a GPU. On one CPU node, `so3lr-tauri-m` runs
1,536 atoms of water 63× faster than `--engine standard`, and takes 2.6 to 1.4 µs per atom and
MD step from 12,288 to 1.5 million atoms.

### Running the CPU engine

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

### What the CPU engine runs

- NVE, NVT (Nosé–Hoover chain and Langevin), isotropic and semi-isotropic NPT,
  [hydrogen mass repartitioning](md.md#hydrogen-mass-repartitioning),
  [holonomic bond constraints and the Monte Carlo barostat](md.md#bond-constraints-and-monte-carlo-npt),
  fixed atoms and FIRE, through the same driver as the
  [flash engine](#gpu-flash-engine): the same integrators, logs, trajectories
  and restart files.
- Orthorhombic boxes at least twice the larger cutoff across, or no box. With the
  [long-range defaults](cli.md#long-range-defaults), a box under 20 Å gets a cutoff that fits it.
  Under NPT, a box that shrinks below the limit stops the run after writing a restart file.
- Long range in real space, PME, or 4-node P3M.

It does not run Ewald, observables, enhanced sampling, the cylinder restraint,
`--flash-devices` above 1, `--verlet-skin`, `--respa-lr`, `so3lr eval`, `tune-ewald` or `So3lrCalculator`. Outside what it runs,
`--engine cpu` stops with the reason before building anything. It never falls back to another
engine.

### Threads and memory

- **Threads.** The kernels use one thread per physical core of the CPUs the process may run on,
  and at most one per 16 atoms. From 65,536 atoms they use every CPU, both hardware threads of a
  core. The threads are pinned.
- **Sockets.** On a node with several sockets, below 65,536 atoms, the engine times one socket
  against all of them during the first few calls, and keeps the faster.
- **Shared nodes.** On a node shared with other jobs, set `SO3LR_CPU_THREADS` to your share of
  the cores. Teams are then left unpinned.
- **NUMA.** Where a socket spans four or more NUMA nodes, the command line interleaves the
  process's memory over them below 32,768 atoms (`SO3LR_CPU_INTERLEAVE=0` turns it off).

### CPU performance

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

### CPU environment variables { #cpu-environment-variables }

| Variable | Meaning |
|---|---|
| `SO3LR_CPU_THREADS` | Kernel threads (default: the process's physical cores). Below the cores, teams are left unpinned. |
| `SO3LR_CPU_SOCKETS` | `auto` (default: time one socket against all), `rule`, `1` or `all`. |
| `SO3LR_CPU_PIN` | `1` (default), `0` (no pinning) or `compact`. |
| `SO3LR_CPU_INTERLEAVE` | Through the command line where a socket spans four or more NUMA nodes: `auto` (default), `socket`, `all` or `0` (no interleaving). |
| `SO3LR_CXX` | The C++ compiler (default `g++`, then `c++`). |
| `SO3LR_CPU_CACHE` | Where the compiled kernels go (default `~/.cache/so3lr/flash_cpu`). |
| `SO3LR_CPU_COMPILE_CACHE` | A directory for JAX's persistent compilation cache, so a new process starts faster. Needed only from Python: MD runs and `so3lr opt` keep [a cache by default](cli.md#environment-variables), which setting this turns off, for GPU runs too. |
| `SO3LR_CPU_KEEP_MEMORY` | `0` leaves glibc's malloc as it is (default: freed memory is kept, with one arena). |
| `SO3LR_CPU_SME` | `0` / `false` / `off` disables ARMv9 SME2 matrix kernels on SME2-capable Apple Silicon (auto-detected by default). |
| `MALLOC_ARENA_MAX=1` | Needed only where JAX starts before the engine is built from Python. |
| `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT` | `PASSIVE` and `10000` unless set: OpenMP's threads spin briefly, then sleep between calls. |

## Larger timesteps (HMR and SETTLE/RATTLE) { #larger-timesteps }

Increasing the MD timestep from `0.5` fs to `1.5`–`3.0` fs multiplies throughput
(`ns/day`) directly on top of `--verlet-skin` and `--respa-lr`:

| Setup | `--dt` | Where it runs |
|---|---|---|
| Standard masses, flexible bonds | 0.5–1.0 fs | `flash`, `cpu`, `standard` |
| `--hydrogen-mass 3.024` (flexible bonds) | 1.5–2.0 fs | `flash`, `cpu`, `standard` |
| `--constraints h_bonds_water` (SETTLE + RATTLE) | 2.0–2.5 fs | single-GPU `flash` and `cpu` (orthorhombic / gas phase) |
| `--constraints h_bonds_water`, `--hydrogen-mass 4.032`, `--hydrogen-mass-scope solute` | 3.0 fs | single-GPU `flash` and `cpu` (orthorhombic / gas phase) |

- **Flexible 1.5–2.0 fs (`--hydrogen-mass`)**: transfers mass from bonded heavy
  atoms to hydrogens while preserving total mass and equilibrium averages, and
  runs across all three engines (including multi-GPU `--flash-devices` and
  tilted cells on single-GPU Flash):

    ```shell
    so3lr nvt --input solvated.xyz --temperature 300 --dt 1.5 \
        --hydrogen-mass 3.024 --verlet-skin 0.8 --respa-lr 2 \
        --md-cycles 1000 --md-steps 1000
    ```

- **Constrained 2.0–3.0 fs (`--constraints` and `--npt-barostat mc`)**: uses
  analytical zero-trig Miyamoto–Kollman SETTLE for rigid waters (`water`) and
  unrolled Newton M-SHAKE/RATTLE for X–H clusters (`h_bonds`, or
  `h_bonds_water` for both) on single-GPU Flash and `--engine cpu`. Under `npt`,
  `--constraints` automatically selects the isotropic Monte Carlo barostat
  (`--npt-barostat mc`), which needs no per-step virial and therefore composes
  with both `--verlet-skin` and `--respa-lr` in NPT too:

    ```shell
    so3lr npt --input solvated.xyz --temperature 300 \
        --pressure 1.0 --dt 3.0 --constraints h_bonds_water \
        --hydrogen-mass 4.032 --hydrogen-mass-scope solute \
        --verlet-skin 0.8 --respa-lr 2 --mc-barostat-interval 20 \
        --md-cycles 1000 --md-steps 1000
    ```

See [Choosing a timestep](md.md#choosing-a-timestep) for degrees of freedom
(`3N - N_c - 3`), thermal-average constraint lengths, Monte Carlo volume-move
options (`--mc-barostat-interval`, `--mc-energy-kernels`), restart mass
rescaling, and physical caveats (proton transfer and periodic covalent
frameworks).
