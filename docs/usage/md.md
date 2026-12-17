# Molecular dynamics

SO3LR runs MD with [JAX-MD](https://github.com/jax-md/jax-md) integrators, and
the forces come from one of three [engines](#md-engines) (two on GPUs, plus the
[CPU engine](cpu-engine.md)).
The trajectories can be saved in `.hdf5` or `.xyz` format. In addition,
checkpoints can be saved as `.npz` files throughout the simulation to restart
if needed.

## Following a run

In an interactive terminal, MD shows its stage and progress with live
temperature and **total energy** graphs (NPT adds volume): `e` changes the
energy plot, Esc hides the graphs while MD continues, and Ctrl+C interrupts.
With redirected output, as in a scheduler log, it writes plain text with a
`Progress … · ns/day · ETA …` line at every checkpoint. Every run also writes a
journal next to its log, so `so3lr show <output-directory>` can follow it from
another terminal, during the run or afterwards. `so3lr start` sets up a run
through menus and saves it as a folder whose `run.sh` starts the run, or
continues it from its checkpoint. See
[Guided setup and monitoring](terminal-ui.md).

## Ensembles

=== "NVT (Nosé–Hoover)"

    Run NVT (constant volume and temperature) simulation with the deterministic
    Nosé–Hoover chain thermostat. This is the default choice for equilibrium
    sampling.

    ```shell
    so3lr nvt --input geometry.xyz --temperature 300 \
        --dt 0.5 --md-cycles 100 --md-steps 100
    ```

=== "NVT (Langevin)"

    Run NVT simulation with the stochastic Langevin thermostat, which has
    stronger ergodicity.

    ```shell
    so3lr nvt-langevin --input geometry.xyz --temperature 300 \
        --dt 0.5 --md-cycles 100 --md-steps 100 --langevin-thermo 1.0
    ```

    Note that `--langevin-thermo` is a dimensionless timescale rather than the
    friction coefficient. The friction is γ = 1 / (`dt` × `langevin_thermo`).

=== "NPT"

    Run NPT (constant pressure and temperature) simulation with the
    Nosé–Hoover chain thermostat and barostat. It requires a periodic,
    orthorhombic cell.

    ```shell
    so3lr npt --input box.xyz --temperature 300 --pressure 1.0 \
        --dt 0.5 --md-cycles 100 --md-steps 100
    ```

=== "NVE"

    Run NVE (constant volume and energy) simulation, with no thermostat.

    ```shell
    so3lr nve --input geometry.xyz --temperature 300 \
        --dt 0.5 --md-cycles 100 --md-steps 100
    ```

    Here `--temperature` only sets the initial velocities.

A run is `md_cycles × md_steps` steps long, with one frame written per cycle.
Use many short cycles for frequent output, and a few long cycles for maximum
throughput.

Periodic MD needs a positive, axis-aligned orthorhombic cell, and NPT a cell
periodic along all three axes. A periodic structure gets P3M for electrostatics
and PME for dispersion by default, with a 10 Å cutoff, 2 Å smearing and 1.55 Å mesh, or
a shorter cutoff and a 1 Å mesh in a cell too small for 10 Å.
`--kspace-electrostatics none --kspace-dispersion none` keeps both terms in
real space, which is the default for the original `so3lr` model (12 Å). See
[Long-range defaults](cli.md#long-range-defaults).

Velocities or momenta in the input file (as in an EXTXYZ frame from an earlier
SO3LR trajectory) are used as the initial velocities. Otherwise, velocities
are drawn at the target temperature.

By default, the geometry is first relaxed with FIRE, capped at 10 × 10 steps
from the command line. Raise the cap in a
[settings file](settings.md#pre-run-relaxation), or skip the relaxation with
`--no-relax`.

A standalone `so3lr opt` shows its latest step, potential energy and maximum
force as it runs, and says whether the force criterion was met or the step
budget ran out. See [Geometry optimization](cli.md#geometry-optimization-opt).

### More NVT options

An NVT run with more of its options set:

```shell
so3lr nvt --input geometry.xyz --output trajectory.hdf5 --temperature 300 \
    --dt 0.5 --md-cycles 1000 --md-steps 1000 \
    --nhc-chain 3 --nhc-steps 2 --nhc-thermo 100.0 \
    --relax --force-conv 0.1 --seed 42 \
    --restart-save checkpoint.npz
```

### Flexible-cell NPT

Flexible-cell NPT is adapted from the jax-md extension of
[Bichelmaier, Carrete and Madsen, Phys. Rev. B 110, 174105 (2024)](https://doi.org/10.1103/PhysRevB.110.174105),
which follows Tuckerman et al. (2006) and Yu et al. (2010). By default, `npt` scales the box isotropically. Set the coupling with
`npt_coupling` in a settings file:

```yaml
ensemble: npt
npt_coupling: semi-isotropic   # isotropic (default) | semi-isotropic
md_P: 1.0
```

| `npt_coupling` | Cell degrees of freedom | Status |
|---|---|---|
| `isotropic` | One scale factor; cell shape fixed | Default |
| `semi-isotropic` | *x* and *y* scale together, *z* independently (membranes and slabs) | Experimental; validate before production use. |
| `anisotropic` | — | Rejected with an error. |

Both couplings run on either [engine](#md-engines).

## MD engines

`so3lr nve`, `nvt`, `nvt-langevin` and `npt` (and `so3lr --settings`) run one of
three engines, which compute the same energy and forces:

- **flash**: fused GPU kernels written in JAX Pallas, with
  [CUDA kernels](#cuda-kernels) in their place on an NVIDIA GPU of compute
  capability 8.0 or newer. In `v0.2.1`, single-GPU CUDA MD on water is
  **3.3–4.3× faster** than `v0.2.0` across `so3lr-tauri-s/m/l` (**~2× faster**
  in `strict` precision) and **~18–20× faster** than `v0.1.0`'s neighbour-list
  MD engine (with `--verlet-skin` and `--respa-lr`). With 40 GB of GPU memory,
  the Pallas kernels run up to 9 million atoms in `minimal` mode (2.7 million
  in `fast` / `default`).
- **standard**: the jax-md neighbour-list potential, which runs every setting on
  any JAX backend.
- **cpu**: the [CPU engine](cpu-engine.md), hand-written C++ kernels behind the
  same driver as flash, for machines without a GPU.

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

### When flash runs

Flash runs only when all of the following hold:

| | Requirement |
|---|---|
| Device | An NVIDIA GPU with compute capability 8.0 or newer, or an AMD MI355X with the `XLA_FLAGS` setting below |
| Model | `so3lr-tauri-s/m/l` (both releases) or the legacy `so3lr` |
| Box | No box (an isolated molecule), or a periodic orthorhombic box of any size the long range reaches across in at most 16 grid cells: every box down to about 1 Å at `lr_cutoff` 12 Å (see [Box size](#box-size)) |
| Ensemble | `nve`, `nvt`, `nvt-langevin`, or `npt` (isotropic or semi-isotropic) |
| Long range | Real space, PME, or 4-node P3M (the default for periodic electrostatics) |

NPT and k-space need a box. The dispersion tail correction,
`kspace_npt_cycles`, Ewald, non-4-node P3M, and observables run on the neighbour-list
engine, and so do fixed atoms outside the cases in
[Freezing atoms](#freezing-atoms) and enhanced sampling outside the cases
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
| `--respa-lr` | `respa_lr` | `1` | Symplectic r-RESPA interval for long-range and k-space forces (e.g. `2`; requires `md_steps % respa_lr == 0`; `nve`/`nvt`/`nvt-langevin`). |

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
  to floating-point rounding.
- **`--respa-lr`** (Flash GPU engine, `nve`, `nvt`, and `nvt-langevin`, single-
  and multi-GPU): single-VJP symplectic r-RESPA splitting that evaluates
  long-range and k-space forces every `N` steps (e.g. `2`; requires
  `--md-steps` divisible by `--respa-lr`). It does not apply to `npt`, because
  the MTK barostat needs the full virial at every step, and is not combined
  with fixed atoms or enhanced sampling.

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
`~/.cache/so3lr/flash_cuda`). It is found through `SO3LR_NVCC`, `CUDA_HOME`,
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

## Box size

Flash takes small periodic boxes. Where a box length is under twice
`lr_cutoff` (20 Å at the 10 Å k-space default), it sums the long range over every
periodic image within the cutoff, and where it is under twice the 4.5 Å
short-range cutoff, the short range too, including an atom's own images. The
result is the same as for the box repeated into a supercell. The images'
walk is limited to 16 grid cells each way, so a long-range cutoff far beyond
the box (for example `--lr-cutoff 1000` in a 12 Å box) is left to the
neighbour-list engine.

The neighbour-list engine needs every box length to be at least twice
`lr_cutoff` and refuses a shorter box. With the
[long-range defaults](cli.md#long-range-defaults) (P3M electrostatics and PME
dispersion, no `--lr-cutoff`), a box under 20 Å gets a cutoff of 0.45 × its
smallest height, which fits. When you set the cutoff and flash does not run
(no supported GPU, or a setting it declines, such as Ewald), for a smaller box
you can:

- lower `--lr-cutoff` and keep both terms in k-space (`--kspace-electrostatics
  p3m --kspace-dispersion pme`, the default for a periodic structure). A cutoff
  below 10 Å needs k-space electrostatics.
- or use the [ASE calculator](ase.md#small-and-skewed-cells).

All periodic CLI MD modes require a positive, axis-aligned orthorhombic cell.
NPT additionally requires periodic boundaries in all three axes. Mixed periodicity, such as
`pbc=[True, True, False]`, is an error. A structure with a cell but
`pbc=False` runs in vacuum.

## Trajectory files

The extension of `--output` picks the format: `.hdf5` / `.h5` for HDF5, and
`.xyz` / `.extxyz` for EXTXYZ. One frame is stored per cycle, and
`save_buffer` frames are buffered between writes. We recommend HDF5 for long
runs.

### HDF5 layout

HDF5 trajectories are frame-major:

| Dataset | Shape |
|---|---|
| `positions`, `momenta` | `(n_frames, n_atoms, 3)` |
| `box` | `(n_frames, 3)` for an isotropic orthorhombic cell, `(n_frames, 3, 3)` for a semi-isotropic one |
| one per recorded [observable](#recording-observables) | `(n_frames, n_atoms)`, except `x` is `(n_frames, n_atoms, features)` and `dipole_vec` `(n_frames, 1, 3)` |

Root attributes:

| Attribute | Content |
|---|---|
| `fractional_coordinates` | Whether `positions` are fractional (true for periodic runs unless `output_cartesian_positions: true`, or with enhanced sampling outside NPT) |
| `trajectory_layout` | `frame-major-v1` |
| `box_convention` | `ase-cell-vectors-as-rows` |
| `atomic_numbers`, `cell_a0` | Species of the written atoms, and the initial cell in Å |
| `ensemble`, `md_dt_fs`, `md_steps` | Ensemble, timestep in fs, MD steps per frame |
| `so3lr_version`, `input_file`, `model_path`, `observables` | Provenance |

Periodic runs store fractional positions by default. Convert them to Å:

```python
import h5py
import numpy as np

with h5py.File("trajectory.hdf5") as f:
    pos = f["positions"][:]             # (n_frames, n_atoms, 3)
    box = f["box"][:]
    if f.attrs["fractional_coordinates"]:
        cell = box if box.ndim == 3 else box[:, None, :] * np.eye(3)
        pos = pos @ cell                # rows of cell are lattice vectors; now Å
```

EXTXYZ frames are always in Cartesian Å.

### Relaxation output and overwriting

- The pre-run relaxation frames go to a separate `<output-stem>_opt.xyz`.
- An existing output is never replaced without `--overwrite`. With it, an HDF5
  file is replaced before integration starts, so a failed run loses the old
  one; use a new output path to keep it.

## Restarts

MD simulations can be restarted from a previously saved checkpoint. This is
useful for extending simulations or recovering from interruptions. To enable
restart:

```shell
# 1. First save a checkpoint during your simulation
#    (rewritten every `save_buffer` cycles and at the end)
so3lr nvt --input geometry.xyz --output traj.xyz --temperature 300 \
    --md-cycles 100 --restart-save checkpoint.npz

# 2. Then restart from this checkpoint to continue the simulation
so3lr nvt --input geometry.xyz --output traj.xyz --temperature 300 \
    --md-cycles 100 --restart-load checkpoint.npz --restart-save checkpoint_new.npz
```

The run resumes at the saved cycle and runs `--md-cycles` more, without the
pre-run relaxation. An EXTXYZ trajectory is appended to. An HDF5 trajectory
needs a new `--output` path, or `--overwrite`.

A settings-file run that sets `restart_save_path` resumes in one step:
`so3lr resume settings.yaml` (or the run folder) runs the cycles still missing
to its `md_cycles`, appends to an EXTXYZ trajectory and writes HDF5 to a new
file. See [Resuming a run](cli.md#resuming-a-run).

### What a restart preserves

The restart will continue the simulation from the exact state where it was
saved, preserving:

- positions, momenta, forces, masses and the box;
- the cycle/step counter;
- the thermostat and barostat state (NVT/NPT);
- the PRNG key for `nvt-langevin`;
- enhanced-sampling state, when `restart_pysages_save_path` is also set (a
  separate `.pkl`; keep it together with the matching checkpoint).

Loading a checkpoint into a different ensemble, or with `restart_reset: true`,
keeps positions, momenta, masses and the box, but starts the
thermostat/barostat state and the cycle counter fresh. An NPT checkpoint
resumes only with the `npt_coupling` it was written with.

A restart sets the centre-of-mass velocity to zero, with or without k-space,
so a box that drifted before (from k-space's
[net force](../advanced/electrostatics.md#net-force)) stops drifting. The log
warns when the drift was larger than 0.1 Å per ns; trajectories written before
the restart still contain it. The momenta are kept as saved with
`kspace_remove_net_force: false`, with `nvt-langevin`, with fixed atoms, and
when a PySAGES state is restarted.

!!! note "Resuming pre-v0.2.1 runs with `auto` k-space"
    Since `v0.2.1`, `kspace_electrostatics: auto` resolves to `p3m` instead of
    `pme`. Runs created with `so3lr start` write `kspace_electrostatics`
    explicitly into `settings.yaml` and are unaffected. If you resume a
    pre-`v0.2.1` run from a hand-written or template YAML with `auto` (or
    unset), set `kspace_electrostatics: pme` explicitly in the YAML to continue
    on PME.

## Freezing atoms

Any subset of atoms can be held fixed during `nve` / `nvt` / `npt`, for example
to keep a surface or a substrate rigid. Constraints can only be set in a
settings file:

```yaml title="settings.yaml"
ensemble: nvt
input_file: geometry.xyz
model: so3lr-tauri-m
md_T: 300
md_cycles: 100
md_steps: 100
relax_before_run: false                  # the relaxation does not take constraints

# --- atom constraints (all optional; omit to run unconstrained) ---
fixed_atom_indices: [0, 1, 2]            # 0-based indices to freeze
# mobile_atom_indices: [3, 4, 5]         # or list the atoms allowed to move
# atom_mask_path: masks.npz              # or load either array from a .npz
fixed_atom_constraint: cartesian_anchor  # default
output_cartesian_positions: false
```

```shell
so3lr --settings settings.yaml
```

Give either `fixed_atom_indices` or `mobile_atom_indices`, and the complement
is derived. `cartesian_anchor` pins frozen atoms in real space, which stays
correct under NPT; the alternative is `fractional`.

The relaxation before MD and `so3lr opt` do not take constraints, so a run
with frozen atoms needs `relax_before_run: false` unless it restarts from a
checkpoint; otherwise it stops with an error.

The flash engine holds `fixed_atom_indices` in `nve`, `nvt` and
`nvt-langevin`: after every step, the frozen atoms go back to their start
positions with zero momentum. Under NPT, and with `mobile_atom_indices` or
`atom_mask_path`, `--engine auto` runs the neighbour-list engine instead, and
the log says why:

```text
Engine: neighbour-list potential (flash cannot: it holds atoms fixed only in nve, nvt and nvt-langevin (the NPT box moves them))
```

## Writing only part of the system

`output_atom_indices` (0-based) restricts the saved trajectory to a subset of
atoms, such as a solute in a large solvent box. MD still propagates the full
system.

```yaml title="settings.yaml — save only the solute"
output_atom_indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

## Recording observables

Any [observable](../advanced/observables.md) can be recorded alongside the
trajectory (or with `observables:` in a settings file):

```shell
so3lr nvt --input geometry.xyz --temperature 300 \
    --observable nn_energy --observable partial_charges
```

## Monitoring stability

If an NVE or NVT run heats or cools steadily, it usually means that the
timestep is too large or the neighbour-list buffers are too small. SO3LR
warns once when the drift of the conserved quantity exceeds a threshold:

```yaml
energy_drift_threshold: 0.1     # meV/atom/ps (default); warn above this rate
drift_warmup_ps: 5.0            # ignore the first 5 ps while equilibrating
```

If the warning triggers, try halving `dt`, raising `--buffer-sr` / `--buffer-lr`,
or switching to `--precision float64`. A run whose energy or temperature
becomes NaN stops with an error.

## Choosing a timestep

A timestep of `0.5` fs is a safe default for systems containing hydrogen.
SO3LR has no constraint algorithm such as SHAKE or RATTLE, so do not use 2 fs
as you would with a classical force field.

## Related

- [Settings file reference](settings.md): every key
- [Command line](cli.md#running-on-a-cluster): batch jobs and chaining restarts
- [Long-range electrostatics](../advanced/electrostatics.md): Ewald/PME/P3M for periodic systems
- [Enhanced sampling](../advanced/enhanced-sampling.md): biased MD and free energies
- [Examples](../examples.md): notebooks for NVT and NPT production runs
