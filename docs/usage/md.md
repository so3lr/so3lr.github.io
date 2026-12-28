# Molecular dynamics

SO3LR runs MD with [JAX-MD](https://github.com/jax-md/jax-md) integrators, and
the forces come from one of three [engines](speed.md#engines): the GPU **flash**
engine, the C++ **CPU** engine, or the standard JAX-MD neighbour-list engine.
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
    Nosé–Hoover chain thermostat and MTK barostat (or the Monte Carlo barostat
    with `--npt-barostat mc` / `--constraints` on the flash and CPU engines).
    It requires a cell periodic along all three axes.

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

Periodic MD needs a cell periodic along all three axes: the single-GPU flash
engine takes periodic cells of any shape (see
[Box size and cell shape](#box-size)), while the neighbour-list and CPU engines
require a positive, axis-aligned orthorhombic cell. A periodic structure gets P3M for electrostatics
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
| `isotropic` | One scale factor; cell shape and angles fixed | Default |
| `semi-isotropic` | *x* and *y* scale together, *z* independently (membranes and slabs; a tilted cell on flash GPU must have *a* and *b* in the *xy* plane and keeps the angle between them) | Experimental; validate before production use. |
| `anisotropic` | — | Rejected with an error. |

Both couplings run on all three [engines](speed.md#engines) with the `mtk`
barostat (`npt_barostat: mc` is isotropic only).

## MD engines

`so3lr nve`, `nvt`, `nvt-langevin` and `npt` (and `so3lr --settings`) run one of
three engines that compute the same energy and forces:

- **flash** (default on GPUs via `--engine auto`): fused CUDA and Pallas GPU
  kernels, with optional Verlet neighbor-list skin (`--verlet-skin`),
  symplectic r-RESPA (`--respa-lr`), and multi-GPU scaling (`--flash-devices`).
- **cpu** (`--engine cpu`): hand-written C++ kernels for Linux x86-64 and
  Apple Silicon machines without a GPU.
- **standard** (`--engine standard`): the JAX-MD neighbour-list potential, on
  any JAX backend. It does not run `--constraints`, `--npt-barostat mc`,
  `--verlet-skin` or `--respa-lr` above 1.

See [Speed](speed.md) for the fastest GPU and CPU settings, engine
requirements, CUDA/Pallas details, kernel precision (`fast`/`strict`), and CPU
threading options.

## Box size and cell shape { #box-size }

Flash takes small periodic boxes. Where a box length (for a tilted cell, the
perpendicular width between opposite faces) is under twice `lr_cutoff` (20 Å at
the 10 Å k-space default), it sums the long range over every periodic image
within the cutoff, and where it is under twice the 4.5 Å short-range cutoff,
the short range too, including an atom's own images. The result is the same as
for the box repeated into a supercell. The images' walk is limited to 16 grid
cells each way, so a long-range cutoff far beyond the box (for example
`--lr-cutoff 1000` in a 12 Å box) is left to the neighbour-list engine.

The neighbour-list and CPU engines need every box length to be at least twice
`lr_cutoff` and refuse a shorter box. With the
[long-range defaults](cli.md#long-range-defaults) (P3M electrostatics and PME
dispersion, no `--lr-cutoff`), a box under 20 Å gets a cutoff of 0.45 × its
smallest height, which fits. When you set the cutoff and flash does not run
(no supported GPU, or a setting it declines, such as Ewald), for a smaller box
you can:

- lower `--lr-cutoff` and keep both terms in k-space (`--kspace-electrostatics
  p3m --kspace-dispersion pme`, the default for a periodic structure). A cutoff
  below 10 Å needs k-space electrostatics.
- or use the [ASE calculator](ase.md#small-and-skewed-cells).

On one GPU, **flash** runs periodic cells of **any shape and orientation**
(triclinic, rotated, or left-handed) across `nve`, `nvt`, `nvt-langevin`, `npt`
(`mtk` barostat) and `so3lr opt`, including `--verlet-skin` and `--respa-lr`.
Isotropic NPT preserves all cell angles; semi-isotropic NPT requires lattice
vectors *a* and *b* to lie in the *xy* plane and keeps the angle between them.
A positive, axis-aligned **orthorhombic** cell is required by `--engine standard`,
`--engine cpu`, multi-GPU `--flash-devices > 1`, enhanced sampling,
`--constraints`, and `--npt-barostat mc`.

Every periodic mode requires periodic boundaries along all three axes. Mixed
periodicity, such as `pbc=[True, True, False]`, is an error. A structure with a
cell but `pbc=False` runs in vacuum.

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
| `box` | `(n_frames, 3)` for an isotropic orthorhombic cell, `(n_frames, 3, 3)` for a tilted or semi-isotropic cell |
| `masses` *(when non-standard)* | `(n_atoms,)` in amu (root attribute up to 60 KiB, root dataset above that), written whenever atomic masses differ from standard element masses (e.g. under [hydrogen mass repartitioning](#hydrogen-mass-repartitioning)) |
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
resumes only with the `npt_coupling` it was written with (unless
`restart_reset: true`). Switching the barostat (`mtk` ↔ `mc`) keeps positions,
momenta, masses and the box, and starts the thermostat, barostat and cycle
counter fresh. A checkpoint written by an HMR run
keeps its repartitioned masses when `--hydrogen-mass` is left unset; passing a
new `--hydrogen-mass` (`1.008` to restore standard element masses) rescales
momenta by `sqrt(m_new / m_old)` so per-atom kinetic energy
and total momentum are preserved.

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

With standard atomic masses and flexible bonds, `0.5` fs is a safe default for
systems containing hydrogen (`1.0` fs is often suitable for thermostatted
condensed-phase runs; check [energy drift](#monitoring-stability) on your
system). Larger timesteps require slowing or constraining the X–H stretch:

| Setup | `--dt` | Engines |
|---|---|---|
| Standard masses, flexible bonds | 0.5–1.0 fs | `flash`, `cpu`, `standard` |
| `--hydrogen-mass 3.024` (flexible bonds) | 1.5–2.0 fs | `flash`, `cpu`, `standard` |
| `--constraints h_bonds_water` (standard masses) | 2.0–2.5 fs | `flash`, `cpu` (orthorhombic / gas phase) |
| `--constraints h_bonds_water`, `--hydrogen-mass 4.032`, `--hydrogen-mass-scope solute` | 3.0 fs | `flash`, `cpu` (orthorhombic / gas phase) |

### Hydrogen mass repartitioning { #hydrogen-mass-repartitioning }

`--hydrogen-mass` (`hydrogen_mass` in YAML, in amu) sets the mass of hydrogen
atoms by transferring the difference from each hydrogen's bonded heavy atom
(nearest non-H within summed covalent radii + 0.4 Å in the starting geometry).
Total mass does not change, and because atomic masses do not enter the
potential energy, equilibrium configurational averages are unchanged while
X–H bond vibrations slow down, allowing a `1.5`–`2.0` fs timestep without bond
constraints on all three engines:

```shell
so3lr nvt --input solvated.xyz --temperature 300 --dt 1.5 \
    --hydrogen-mass 3.024 --md-cycles 1000 --md-steps 1000
```

- **`--hydrogen-mass-scope`** (`hydrogen_mass_scope`): `all` (default, every H
  including water) or `solute` (water O and H keep standard element masses,
  useful when water is held rigid by `--constraints`).
- **Limits**: every changed H must be bonded to a heavy atom (no `H2`, free `H`
  or `H+`), no heavy atom may drop below `1.0` amu (for example `CH4` at `4.0`
  amu is refused), and HMR cannot be combined with enhanced sampling
  (`do_enhanced_sampling`).
- **Restarts and trajectories**: non-standard masses are saved in checkpoints
  and HDF5 trajectories (`masses`). Passing `--hydrogen-mass 1.008` on a
  restart restores standard element masses and rescales momenta to preserve
  per-atom kinetic energy.

### Bond constraints and Monte Carlo NPT { #bond-constraints-and-monte-carlo-npt }

On the **flash** and **CPU** engines (single GPU or CPU node, orthorhombic cell
or gas phase, without frozen atoms or enhanced sampling), `--constraints`
(`constraints` in YAML) holds X–H bonds and/or water molecules rigid:

- `water`: rigid 3-site waters (O–H, O–H and H–H) via analytical zero-trig
  Miyamoto–Kollman SETTLE.
- `h_bonds`: every covalent X–H bond via unrolled cluster Newton
  M-SHAKE/RATTLE.
- `h_bonds_water`: analytical SETTLE for waters plus M-SHAKE/RATTLE for all
  non-water X–H clusters.

```shell
so3lr npt --input solvated.xyz --temperature 300 \
    --pressure 1.0 --dt 3.0 --constraints h_bonds_water \
    --hydrogen-mass 4.032 --hydrogen-mass-scope solute \
    --verlet-skin 0.8 --respa-lr 2 --mc-barostat-interval 20 \
    --md-cycles 1000 --md-steps 1000
```

Target bond lengths and water geometry are fixed to SO3LR's own thermal-average
values rather than the input structure's instantaneous distances (for S–H, not
in the table, the starting geometry's mean is used). Temperature reporting,
Nosé–Hoover (`nvt`), and g-BAOAB Langevin (`nvt-langevin`) count
`3N - N_c - 3` degrees of freedom. Constrained X–H bonds cannot break, so do
not enable `h_bonds` or `h_bonds_water` when modelling proton transfer or
covalent H reactions.

Under `npt`, `--constraints` automatically selects the isotropic **Monte Carlo
barostat** (`--npt-barostat mc`, also available without constraints):

- Every `--mc-barostat-interval` steps (default `25`; adjusted, with a warning,
  when it does not fit `--md-steps` and `--respa-lr`), it proposes a uniform
  move in `ln V` that scales the orthorhombic box and each connected
  molecule's centre of mass while keeping intramolecular geometries rigid,
  adapting its proposal width toward 25–75 % acceptance. Structures covalently
  bonded to their own periodic image (such as MOFs or covalent crystals) are
  refused; use unconstrained `mtk` NPT for those.
- Volume-move Metropolis acceptance compares potential energies on `strict`
  Flash kernels by default (`--mc-energy-kernels strict`) while MD steps run on
  `fast` kernels, avoiding the ~0.1–0.3 *k*~B~*T* energy noise of `fast`
  kernels between nearby volumes (`--mc-energy-kernels md` reuses the MD
  kernels).
- Unlike `mtk`, `--npt-barostat mc` needs no per-step virial, so it composes
  with both `--verlet-skin` and `--respa-lr` under NPT.

## Related

- [Speed](speed.md): GPU Flash engine, Verlet skin, r-RESPA, CUDA kernels, the CPU engine, and [larger-timestep recipes](speed.md#larger-timesteps)
- [Settings file reference](settings.md): every key
- [Command line](cli.md#running-on-a-cluster): batch jobs and chaining restarts
- [Long-range electrostatics](../advanced/electrostatics.md): Ewald/PME/P3M for periodic systems
- [Enhanced sampling](../advanced/enhanced-sampling.md): biased MD and free energies
- [Examples](../examples.md): notebooks for NVT and NPT production runs
