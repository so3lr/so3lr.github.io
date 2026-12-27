# API reference

The public Python API is small. Everything below is importable from `so3lr`.

```python
from so3lr import (So3lrCalculator, FlashCalculator, So3lrEngine, So3lrPotential,
                   to_jax_md, Graph, So3lr)
```

!!! warning "`mixed` and `float64` need x64 enabled first"
    For `precision="mixed"` or `"float64"`, or float64 positions, enable
    64-bit arrays before importing SO3LR:

    ```python
    from jax import config
    config.update("jax_enable_x64", True)
    ```

    Without it, the calculators raise an error for an explicit `mixed` or
    `float64` and run an unset precision in `float32`. The CLI does this for
    you.

## `So3lrCalculator`

The ASE calculator. See [ASE calculator](../usage/ase.md).

```python
So3lrCalculator(
    model=None,                                # bundled name or path; None -> so3lr-tauri-m-2606
    lr_cutoff=12.0,
    dispersion_energy_cutoff_lr_damping=2.0,
    calculate_stress=False,
    calculate_hessian=False,
    precision=None,                            # 'float32' | 'mixed' | 'float64'; None -> 'mixed' ('float32' without x64)
    has_aux=False,
    observables=None,
    output_atom_indices=None,
    kspace_electrostatics=None,                # 'ewald' | 'pme' | 'p3m'
    kspace_smearing=None,
    kspace_spacing=None,
    charge_embed_total_charge=None,            # None -> the system's total charge
    charge_equilibration_total_charge=None,    # None -> the system's total charge
    neighbor_backend="auto",                   # 'auto' | 'glp' | 'exact'
    matmul_precision="highest",                # 'highest' (full float32) | 'high' | 'default'
    dtype=None,                                # older spelling of the model's dtype
)
```

Results are stored in `calc.results`:

| Key | When |
|---|---|
| `energy`, `forces` | Always |
| `stress` | `calculate_stress=True` |
| `hessian` | `calculate_hessian=True` |
| `aux` | `has_aux=True`; see [Observables](../advanced/observables.md) |

`kspace_electrostatics` requires both `kspace_smearing` and `kspace_spacing`.

| Keyword | Meaning |
|---|---|
| `precision` | `float32` or `float64` throughout, or `mixed`: a float32 model with float64 positions, displacements and results. See [Choosing precision](../usage/ase.md#choosing-precision). |
| `dtype` | The older way to set the model's dtype. `np.float64` alone means `precision="float64"`; `np.float32` alone leaves the precision unset (`mixed` with x64). A `dtype` that contradicts `precision` raises an error. Use `precision`. |
| `charge_embed_total_charge` | Overrides the total charge the network's charge embedding sees. |
| `charge_equilibration_total_charge` | Overrides the total charge that charge equilibration conserves. |
| `neighbor_backend` | `auto` uses explicit periodic images when the minimum image would be wrong or overflow; `glp` forces the minimum image, `exact` forces explicit images. The [`matscipy` extra](../installation.md#optional-extras) speeds up the explicit search. |
| `matmul_precision` | Float32 matrix-product precision (`"highest"` runs full IEEE float32 on GPU, avoiding TF32 periodic-distance rounding; `"default"` restores JAX's default). |

`calculate_stress`, `calculate_hessian` and observable `_grad`/`_jac` outputs
are mutually exclusive.

This name is an alias for `so3lr.ase_utils.make_ase_calculator`. The legacy
keyword `workdir=` takes precedence over `model=`. Unknown keywords are
forwarded into the long-range setup, not rejected, so a misspelling is not
reported.

## `FlashCalculator`

An ASE calculator on the [flash engine](../usage/speed.md#engines): energy and
forces only, faster than `So3lrCalculator` on large systems.

```python
FlashCalculator(
    model=None,                                # bundled name or path; None -> so3lr-tauri-m-2606
    lr_cutoff=12.0,
    dispersion_damping=2.0,
    precision=None,                            # as So3lrCalculator
    kspace_electrostatics=None,                # None | 'pme' | 'p3m'
    kspace_smearing=None,
    kspace_spacing=None,
    kspace_dispersion=None,                    # None | 'pme'
    kspace_dispersion_smearing=None,
    kspace_dispersion_spacing=None,
    charge_embed_total_charge=None,
    charge_equilibration_total_charge=None,
    flash_mode="auto",                         # memory mode, as --flash-mode
    flash_devices=1,                           # GPUs of this node
    flash_kernels="auto",                      # 'auto' | 'pallas' | 'cuda', as --flash-kernels
    matmul_precision="highest",
)
```

It takes periodic cells of any shape on one GPU (orthorhombic with
`flash_devices > 1`), including cells shorter than twice the
cutoffs (summed over their periodic images; see
[Box size and cell shape](../usage/md.md#box-size)), or no cell (`pbc=False`), on a GPU where
flash runs (see
[When flash runs](../usage/speed.md#when-flash-runs)). Anything else raises an
error that names the reason; `So3lrCalculator` takes any structure. Charge
and spin come from `atoms.info`, as for `So3lrCalculator`. There is no
stress. Its kernels run in the `strict`
[kernel precision](../usage/speed.md#kernel-precision).

## `So3lrEngine`

Energy and forces of one fixed set of atoms, call after call: the force
callback an MD code outside JAX-MD needs (OpenMM, i-PI, LAMMPS, a loop of
your own). See
[Custom integrations](../advanced/integrations.md#from-another-md-code).

```text title="signature"
engine = So3lrEngine(
    numbers,                                   # atomic numbers, (n_atoms,)
    model=None,                                # bundled name or path; None -> so3lr-tauri-m-2606
    *,
    charge=0.0,                                # total charge, e
    multiplicity=1,                            # 2S + 1
    lr_cutoff=12.0,
    dispersion_damping=2.0,
    precision=None,                            # as So3lrCalculator
    kspace_electrostatics=None,                # None | 'ewald' | 'pme' | 'p3m'
    kspace_smearing=None,                      # None -> 4.0 Å
    kspace_spacing=None,                       # None -> 2.0 Å
    kspace_dispersion=None,                    # None | 'ewald' | 'pme'
    kspace_dispersion_smearing=None,           # None -> 2.0 Å
    kspace_dispersion_spacing=None,            # None -> 3.0 Å
    engine="auto",                             # 'auto' | 'flash' | 'standard' | 'cpu'
    skin=0.0,                                  # neighbour-list skin, Å
    matmul_precision="highest",
)

energy, forces = engine(positions, box)        # Å, and Å or None -> eV, eV/Å
```

Everything after `model` is keyword-only. The atoms, charge and spin are
fixed when the engine is built; the positions and the box change from call to
call. `positions` is `(n_atoms, 3)` in Å.
`box` holds the lattice vectors as **rows** (`atoms.cell[:]`), in Å, or is
`None` (or all zeros) for free space; a box with no volume raises an error.
The call returns the energy in eV as a `float` and the forces in eV/Å as a
float64 NumPy array. There is no stress.

For each new box, the engine takes the first of three backends that can
compute it:

| Backend | Takes |
|---|---|
| flash | Boxes of any shape, including ones shorter than twice the cutoffs, or no box, on a GPU where [flash runs](../usage/speed.md#when-flash-runs). Long range in real space, PME, or 4-node P3M. |
| neighbour lists (`to_jax_md`) | Orthorhombic boxes whose every length is at least twice the sum of the larger cutoff and `skin`, or no box. The lists are updated on the device and allocated again when they overflow. |
| exact images (`So3lrCalculator` with `neighbor_backend="exact"`) | Any other box, triclinic or thin. The neighbour list is built on the CPU at every call. |

`engine="auto"` takes that order. Where flash cannot run here (no supported
GPU, a setting it declines) or does not import, it is skipped without a
message; check the `backend` attribute. Where flash fails while running, the
engine warns and stops using it for good. `"flash"` raises an error where flash
cannot run, and `"standard"` never uses flash, as `--engine` does for the CLI.
`"cpu"` runs every call on the [CPU engine](../usage/speed.md#cpu-engine) and raises
an error where it cannot run: it takes orthorhombic boxes at least twice the
larger cutoff across, or no box without k-space, with the long range in real
space, PME, or 4-node P3M. Build it before anything else in the process computes with JAX,
and set `JAX_PLATFORMS=cpu` on a machine with a GPU.
The `backend` attribute names the backend of the last call. Under a barostat,
flash is laid out once more with NPT's margin when the box first moves, so
later boxes within a few per cent compile nothing; a new PME mesh still
compiles.

| Keyword | Meaning |
|---|---|
| `precision` | `float32` or `float64` throughout, or `mixed`: a float32 model with float64 positions and sums. Unset, `mixed` with `jax_enable_x64` and `float32` without. |
| `kspace_electrostatics` | `ewald`, `pme` or `p3m`; `None` keeps electrostatics in real space up to `lr_cutoff`. Smearing and spacing default to 4.0 Å and 2.0 Å. |
| `kspace_dispersion` | `pme` or `ewald`; `None` keeps dispersion in real space up to `lr_cutoff`. Smearing and spacing default to 2.0 Å and 3.0 Å. |
| `kspace_*_smearing`, `kspace_*_spacing` | Only with the matching k-space method; given alone they raise an error. |
| `engine` | `auto`, `flash`, `standard` or `cpu`, as above. Flash and the CPU engine take PME and 4-node P3M, so Ewald runs on the other two backends. |
| `skin` | Neighbour-list skin, Å. The lists are updated at every call either way. |
| `matmul_precision` | What the model's matrix products run in; `"highest"` is full float32. |

Unlike `so3lr md`, the engine does not switch k-space on for a periodic box: pass
`kspace_electrostatics="p3m"` (and `kspace_dispersion="pme"`) for the long
range MD uses by default, and its smearing and spacing to match the CLI's.

K-space dispersion is refused on a box that falls back to exact images (such as
a triclinic or thin cell without flash, or with Ewald), since exact images have
no dispersion in k-space.

The forces are the model's: with PME/P3M, they keep the small mesh net force (see
[Net force](../advanced/electrostatics.md#net-force)). Remove the net force
yourself if your integrator does not remove centre-of-mass motion.

The engine pickles as its constructor arguments, so a host that serializes
its force objects gets a copy that compiles again at its first call.

## `FlashDomains`

For a system too large for one GPU, `so3lr.flash.domains.FlashDomains`
computes the energy and forces one domain at a time. The box is cut into
domains with halos, and the result equals one whole-system call. The domains
can be shared over several GPUs of one node. It is a Python API only; the CLI
does not use it.

```python
import jax.numpy as jnp
from ase.io import read
from so3lr.flash.loader import load_params
from so3lr.flash.domains import FlashDomains, pick_splits

atoms = read("large_box.xyz")                  # orthorhombic, periodic
params, statics = load_params("so3lr-tauri-m", precision="float32", lr_cutoff=12.0)
domains = FlashDomains(
    params, statics, atoms.get_atomic_numbers(), atoms.cell[:],
    splits=(2, 2, 2),                          # domains per axis
    devices=1,                                 # or several GPUs of this node
)
energy, forces = domains.energy_forces(jnp.asarray(atoms.get_positions()))
```

- Long range is real space only; PME is refused.
- Each domain must be at least as wide as its halo, and at least one axis must
  be split. `pick_splits` suggests a split for a given GPU memory.
- Force calls run at matmul precision `"highest"` by default, so the float32
  energy does not depend on the split.

## `So3lrPotential`

A pure JAX potential energy function. See
[Custom integrations](../advanced/integrations.md#the-potential-energy-function).

```python
So3lrPotential(
    model=None,                                # bundled name or path; None -> so3lr-tauri-m-2606
    lr_cutoff=12.0,
    dispersion_energy_cutoff_lr_damping=2.0,
    dtype=np.float32,
    coulomb_kspace_method="pme",               # 'ewald' | 'pme' | 'p3m'
    coulomb_kspace_interp_nodes=4,
    dispersion_kspace_method=None,             # None | 'ewald' | 'pme'
    dispersion_kspace_interp_nodes=4,
    charge_embed_total_charge=None,
    charge_equilibration_total_charge=None,
)
```

The returned object is called on a [`Graph`](#graph):

```python
potential = So3lrPotential(model="so3lr-tauri-m")

energies = potential(graph)                    # per-atom energies, shape (n_atoms,)
energies, aux = potential(graph, has_aux=True)
total_energy = energies.sum()
```

The gradient with respect to `graph.positions` is not the force; see
[Forces](../advanced/integrations.md#forces). On GPU, float32 matrix products
run in `"highest"` (full IEEE float32) unless `jax_default_matmul_precision` or
`jax.default_matmul_precision` is set by the caller. This name is an alias for
`so3lr.potential.make_potential_fn`.

## `to_jax_md`

Connects a `So3lrPotential` to JAX-MD. See
[Custom integrations](../advanced/integrations.md#driving-jax-md-directly).

```text title="signature"
neighbor_fn, neighbor_fn_lr, energy_fn = to_jax_md(
    potential,
    displacement_or_metric,
    box_size,                        # None -> treated as a very large box
    species=None,
    dr_threshold=0.,                 # > 0 is experimental
    capacity_multiplier=None,        # None -> the two buffer multipliers are used
    buffer_size_multiplier_sr=1.25,
    buffer_size_multiplier_lr=1.25,
    minimum_cell_size_multiplier_sr=1.0,
    minimum_cell_size_multiplier_lr=1.0,
    disable_cell_list=False,
    fractional_coordinates=True,
    total_charge=0.0,
    num_unpaired_electrons=0.0,
    precision=None,                  # None -> follow the positions dtype
    remove_net_force=False,          # True -> forces minus their mean (k-space)
    **neighbor_kwargs,               # forwarded to jax_md.partition.neighbor_list
)
```

`energy_fn(positions, neighbor=..., neighbor_lr=..., box=...)` returns the
total energy, or with `has_aux=True` the per-atom energies and the auxiliary
outputs. On GPU, `energy_fn` and its first and second derivatives run float32
matrix products in `"highest"` unless the caller sets
`jax_default_matmul_precision` or `jax.default_matmul_precision`.

!!! warning "`fractional_coordinates` defaults to `True`"
    Pass `fractional_coordinates=False` when you feed cartesian positions.

## `Graph`

The input type of `So3lrPotential`, a `collections.namedtuple`. Its fields are
listed in [Custom integrations](../advanced/integrations.md#the-graph-object).

!!! warning "`Graph.cell` holds lattice vectors as columns"
    `cell` is `atoms.cell.T`, or `None` in vacuum. Rows instead of columns give
    wrong k-space results on non-orthogonal cells, without an error.

## `So3lr`

A lower-level constructor (`so3lr.base_calculator.make_so3lr`) that returns
the raw model function, mapping an input dictionary to an output dictionary
(with `forces` unless `calculate_forces=False`). We recommend
`So3lrCalculator` or `So3lrPotential` instead.

```python
So3lr(
    model=None,                                # bundled name or path; None -> so3lr-tauri-m-2606
    lr_cutoff=12.0,
    dispersion_energy_cutoff_lr_damping=2.0,
    calculate_forces=True,
    output_intermediate_quantities=None,
    charge_embed_total_charge=None,
    charge_equilibration_total_charge=None,
    kspace_electrostatics=None,                # 'ewald' | 'pme' | 'p3m'
    kspace_interp_nodes=4,
    kspace_dispersion=None,                    # None | 'ewald' | 'pme'
    kspace_dispersion_interp_nodes=4,
)
```

Observable `_grad` / `_jac` suffixes work only through `So3lrCalculator`. On
GPU, float32 matrix products run in `"highest"` unless the caller sets
`jax_default_matmul_precision` or `jax.default_matmul_precision`. See
[Gradients and Hessians](../advanced/derivatives.md).

## Model registry

`so3lr.model_registry` resolves names to bundled checkpoints.

```python
from so3lr.model_registry import (
    resolve_model, canonical_models, model_aliases, available_models,
    DEFAULT_MODEL,
)
```

| Function | Returns |
|---|---|
| `canonical_models()` | Tuple of canonical names, one per bundled directory. |
| `model_aliases()` | `dict` mapping each floating alias (`so3lr-tauri-s/m/l`) to its canonical name. |
| `available_models()` | Every accepted name, canonical first. |
| `resolve_model(name_or_path=None)` | A `ModelSpec`. `None` uses `DEFAULT_MODEL`. |
| `DEFAULT_MODEL` | The name used when nothing is specified: `"so3lr-tauri-m-2606"`. |

`resolve_model` raises `FileNotFoundError` when the argument is neither a
registered name nor an existing path.

### `ModelSpec`

A frozen dataclass with the following attributes:

| Attribute | Meaning |
|---|---|
| `dir` | Directory holding `params.pkl` and/or `checkpoints/`. |
| `family` | `"v2"` for the `so3lr-tauri-s/m/l` models, `"vanilla"` for the original `so3lr`, `"custom"` for user paths. |
| `head_index` | Theory-level head to read predictions from. |
| `from_file` | `True` when a `params.pkl` export is present. |

It also unpacks as the legacy `(dir, from_file, head_index)` triple, but
attribute access is preferred:

```python
spec = resolve_model("so3lr-tauri-m")
dir_, from_file, head = resolve_model("so3lr-tauri-m")   # still works
```

## Version

```python
import so3lr
so3lr.__version__
```

## Command-line entry point

`so3lr` on the command line maps to `so3lr.cli.so3lr_cli:main`. See
[Command line](../usage/cli.md).
