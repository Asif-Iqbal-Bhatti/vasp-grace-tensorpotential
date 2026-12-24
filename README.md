<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="vasp-grace logo: a 3×3 lattice with one bonded path" width="96">
  </picture>
</p>

# vasp-grace-tensorpotential

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.3.0-blue)](pyproject.toml)
[![Website](https://img.shields.io/badge/docs-website-0b7285)](https://asif-iqbal-bhatti.github.io/vasp-grace-tensorpotential/)

**Run your VASP inputs on a GRACE machine-learning potential, then study defects, ion transport and topological phonons with the same model.**

vasp-grace reads `POSCAR` and `INCAR`, computes energies, forces and stresses with a [GRACE](https://doi.org/10.1103/PhysRevX.14.021036) model (TensorFlow, GPU accelerated), and writes `OUTCAR`, `OSZICAR`, `CONTCAR` and `XDATCAR` the way VASP does. Eleven command-line tools build on it.

**Website:** <https://asif-iqbal-bhatti.github.io/vasp-grace-tensorpotential/>

---

## What do you want to do?

| I want to… | Command | More |
|---|---|---|
| Run my VASP inputs (relax, MD, phonons, elastic constants) on a potential | `vasp-grace` | [VASP drop-in](#vasp-drop-in) |
| Check that a model is physically consistent on my structure before a long run | `grace-check` | [Physics checks](#physics-checks-before-a-long-run) |
| Find structures the model has not seen, to label with DFT | `grace-active-learning` | [Uncertainty](#uncertainty-when-to-trust-the-model) |
| Train a model on my own VASP runs, and measure what it brought | `grace-finetune` | [Fine-tuning](#fine-tuning-on-your-vasp-runs) |
| Sample site disorder or swaps with Monte Carlo | `grace-mc` | [Uncertainty](#uncertainty-when-to-trust-the-model) |
| Build an edge, screw or mixed dislocation | `grace-dislocation` | [Dislocations](#dislocations) |
| Compute a migration barrier with climbing-image NEB | `grace-neb` | [Barriers and diffusion](#barriers-and-diffusion) |
| Get diffusion coefficients, ionic conductivity and an activation energy from MD, with error bars | `grace-diffusion` | [Barriers and diffusion](#barriers-and-diffusion) |
| Find single ion hops and the hop network in MD | `grace-lihopping` | `--help` |
| Get thermal expansion, heat capacity and bulk modulus versus temperature, or the temperature where one phase replaces another | `grace-qha` | [Heat and phase stability](#heat-and-phase-stability) |
| Compute lattice thermal conductivity | `grace-kappa` | `--help` |
| Know whether a crystal can be a band insulator, and whether that survives soft phonons and temperature | `grace-symmetry` | [Symmetry and chirality](#band-insulator-verdict-and-chirality) |
| Find phonon Weyl points and their topological charges | `grace-topo-phonons` | [Phonon Weyl points](#phonon-weyl-points) |
| Compute phonon Zak phases and Berry curvature | `grace-phonon-berry` | [Phonon Weyl points](#phonon-weyl-points) |
| Find circular (chiral) phonons and their handedness | `grace-chiral-phonons` | [Chiral phonons](#chiral-phonons) |
| Predict what a laser pulse does to a crystal: new structure, new symmetry, light-induced chirality | `grace-light` | [Light-driven structures](#light-driven-structures) |
| Find out what a crystal can compute with light pulses, and which vibration holds the answer | `grace-compute` | [Crystals as computers](#crystals-as-computers) |
| Follow phonon nodes and their charges with temperature | `grace-topo-phonons --temperature` | [Phonon nodes versus temperature](#phonon-nodes-versus-temperature) |
| Follow phonon nodes under pressure or strain, or check them across GRACE models | `grace-topo-phonons --pressure`, `--strain`, `--committee` | [Pressure, strain, models](#phonon-nodes-under-pressure-strain-and-across-models) |
| Fingerprint a structure without using symmetry (grain boundaries, amorphous regions) | `grace-topology` | `--help` |
| Build a twisted bilayer at a commensurate angle | `grace-moire` | `--help` |

Every command has `--help`. Those that evaluate a potential take `--model` (any GRACE model, see [Choosing a model](#choosing-a-grace-model)).

---

## Install

```bash
git clone https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential
cd vasp-grace-tensorpotential
pip install -e .
```

Optional extras, installed the same way (`pip install -e ".[condmat]"`):

| Extra | Adds | Needed for |
|---|---|---|
| `condmat` | [phonopy](https://phonopy.github.io/phonopy/), [symfc](https://github.com/symfc/symfc) | symmetrized force constants in the phonon topology tools; `grace-topo-phonons --temperature` |
| `tda` | gudhi | full β₁/β₂ persistent homology in `grace-topology` |
| `examples` | marimo | the interactive notebook |
| `dev` | pytest, black, pylint | development |

The first use of a GRACE foundation model downloads it to `~/.cache/grace/`.

---

## Quick start

**1. Run a VASP-style calculation.** Use your usual `POSCAR` and an `INCAR` with one extra tag:

```
GRACE_MODEL = GRACE-2L-OAM
IBRION = 2        # relax with FIRE
ISIF   = 3        # positions and cell
NSW    = 200
EDIFFG = -0.01
```

```bash
vasp-grace --poscar POSCAR --incar INCAR
```

You get `OUTCAR`, `OSZICAR` and `CONTCAR` as from VASP, so existing scripts keep working.

**2. Analyse the result with a tool:**

```bash
grace-symmetry     --poscar CONTCAR                 # band-insulator verdict, soft modes, chirality
grace-topo-phonons --poscar CONTCAR --node 0 0 0    # charges of the phonon nodes at Γ
```

**3. Or explore interactively:**

```bash
pip install -e ".[examples]"
marimo edit examples/quickstart.py
```

The notebook relaxes a crystal, fits its equation of state and tries the analysis tools with live controls. For fcc Cu with `GRACE-2L-OAM` it gives V₀ = 11.84 Å³ and B₀ ≈ 142 GPa.

---

## How it fits together

```
POSCAR + INCAR ──► vasp-grace ──► OUTCAR · CONTCAR · XDATCAR · ELASTIC_Cij_GPa.dat
                       │
      ┌────────────────┼──────────────────────────┐
      ▼                ▼                          ▼
 Structure and     Ion dynamics            Condensed matter (condmat/)
 uncertainty       and transport           ─────────────────────────────
 ───────────────   ──────────────          grace-symmetry      verdict, chirality
 check             neb                     grace-topo-phonons  Weyl points, charges
 active-learning   diffusion               grace-phonon-berry  Zak phase, curvature
 finetune          lihopping               grace-chiral-phonons  angular momentum
 mc                kappa                   grace-light         structure under a laser pulse
 dislocation       qha                     grace-compute       logic with light pulses
                                           grace-topology      persistent homology
                                           grace-moire         twisted bilayers
```

Outputs feed each other. For example, `vasp-grace` with `IBRION = 6, ISIF = 3` writes the elastic tensor that `grace-dislocation --method anisotropic` reads.

---

## Choosing a GRACE model

`--model` (or `GRACE_MODEL` in the `INCAR`) accepts any GRACE foundation model or a path to your own fine-tuned model. The default is `GRACE-2L-OAM`. Run `grace_models list` to see all models and which are downloaded.

| Model | When to use it |
|---|---|
| `GRACE-2L-OAM` | Default. Energies line up with Materials Project–style PBE data |
| `GRACE-2L-OMAT` | Fitted on OMat24 alone |
| `GRACE-2L-OMAT-medium-*`, `-large-*`, `GRACE-2L-SMAX-*` | Newer models with built-in per-atom uncertainty (`--calm`) |
| `GRACE-1L-*`, `GRACE-FS-*` | Faster, for long MD on large cells |
| any `…-fp64` | Double precision, for phonons and elastic constants where finite differences amplify noise |

<details>
<summary>How GRACE model names are built</summary>

Names follow `GRACE-<architecture>-<training data>[-<size>][-<variant>][-fp64]`:

| Part | Options | Meaning |
|---|---|---|
| Architecture | `FS`, `1L`, `2L`, `3L` | `FS` (Finnis–Sinclair-like) and `1L` are local single-layer models. `2L` adds a second message-passing layer (semi-local). `3L` is the three-layer generation. |
| Training data | `OAM`, `OMAT`, `SMAX`, `SMAX-OMAT` | `OAM`: pre-fitted on OMat24, fine-tuned on sAlex + MPtraj. `OMAT`: OMat24 only. `SMAX`, `SMAX-OMAT`: newer training sets (`grace_models info <name>`). |
| Size | `medium`, `large` | Larger is more accurate and slower. |
| Variant | `base`, `ft-E`, `ft-AM` | The base model and its fine-tuned variants. |
| Precision | `-fp64` | Full double precision; the bare name is fp32. |

The foundation models are released under the Academic Software License.

</details>

---

## Uncertainty: when to trust the model

`grace-active-learning` and `grace-mc` flag structures the model has not seen, so you can label them with DFT and [fine-tune](#fine-tuning-on-your-vasp-runs).

| | CALM (`--calm MODEL`) | Committee (`--models m1 m2 …`) |
|---|---|---|
| Needs | One model with built-in uncertainty | Two or more models |
| Signal | Per-atom extrapolation grade γ; γ > 1 means outside the training data | Spread of predicted forces (eV/Å) |
| Default threshold | γ > 1 | σ_F > 0.1 eV/Å |
| Cost | One evaluation | One per model |

```bash
grace-active-learning --xdatcar XDATCAR --calm GRACE-2L-OMAT-medium-ft-AM --stride 10
grace-mc --poscar POSCAR --model GRACE-2L-OMAT-medium-ft-AM --calm --swap Cl S --temperature 800
```

Both write `uncertainty_log.dat` and `flagged/POSCAR_*`. Example: on the 108-atom argyrodite cell in `tests/POSCAR` with `GRACE-2L-OMAT-medium-base`, max γ is 0.85 for the relaxed cell and 1.50 and 3.51 after random displacements of 0.3 and 0.6 Å, so only the distorted cells are flagged. In Python, `load_calculator(name, uq=True)` from `vasp_grace.calculator` gives per-atom γ in `calc.results["gamma"]`.

---

## Fine-tuning on your VASP runs

```bash
grace-finetune --data runs/ --dry_run      # check the data and write the inputs
grace-finetune --data runs/                # train, then compare both models on unseen runs
```

`grace-finetune` reads every `vasprun.xml` below a folder, trains a GRACE foundation model on them with `gracemaker`, and reports the errors before and after on runs that were not used in training. With `grace-active-learning` and `grace-check` it closes the loop:

```
MD with the model ─► grace-active-learning ─► VASP on the flagged structures ─► grace-finetune ─► grace-check ─► MD
```

It looks after the mistakes that spoil a fit or make it look better than it is:

- Frames whose electronic loop did not converge are left out, and so are band-structure runs and huge forces.
- Runs with a different `ENCUT`, functional, vdW correction, +U or `POTCAR` are refused, with the names of the odd ones.
- The data are split by run, not by frame, and restarts stay with the run they continue. The final errors come from a third set that is not used to choose the best checkpoint either.
- If the new model is worse on unseen runs, the report says so.

As a test without DFT, 28 MgO frames were labelled by another GRACE model. In two minutes on a laptop GPU, the force error on unseen runs went from 0.35 to 0.17 eV/Å and the energy error from 34 to 7 meV/atom.

<details>
<summary>Options and limits</summary>

- `--frozen` trains the readout only, for very little data. `--updates`, `--batch` and `--lr` control the training; lower `--batch` if the GPU runs out of memory.
- On a cluster: `--dry_run`, then `gracemaker input.yaml` in the output folder, then `--evaluate`.
- At most 50 frames are taken from one run (`--per_run`), because neighbouring MD frames carry little new information.
- With fewer than three independent runs, each run is cut in time instead, and the report warns that the errors are then optimistic.
- The reader was compared with ASE's on 51 VASP output files from the pymatgen test set.
- The errors hold for structures like those in the test set, not for others.

</details>

---

## VASP drop-in

`vasp-grace` reads the tags below and ignores the rest, so an existing `INCAR` works unchanged.

| To run | Set |
|---|---|
| Single point | `NSW = 0` (or `IBRION = -1`) |
| Relaxation | `IBRION = 1` (LBFGS) or `2` (FIRE); `ISIF = 3` relaxes the cell too |
| Molecular dynamics | `IBRION = 0`, `MDALGO`, `TEBEG`, `POTIM`; `ISIF ≥ 3` gives NPT |
| Phonons | `IBRION = 5` or `6`, `LPHON_DISPERSION = .TRUE.`, `PHON_DOS = 1` |
| Elastic constants | `IBRION = 6` with `ISIF = 3` |

<details>
<summary>Full INCAR reference</summary>

| Tag | Default | Effect |
|---|---|---|
| `GRACE_MODEL` | `GRACE-2L-OAM` | Model name or path |
| `IBRION` | `-1` | `-1` single point · `0` MD · `1` LBFGS · `2` FIRE · `5`/`6` finite-displacement phonons · `7`/`8` not supported (DFPT) |
| `NSW` | `0` | Ionic or MD steps; `0` gives a single point |
| `ISIF` | `3` | Relaxation: `3` positions + cell, `4` cell shape at fixed volume, otherwise positions only. MD: `≥3` switches to NPT. Phonons: `≥3` also computes the elastic tensor |
| `EDIFFG` | `-0.01` | Negative: force criterion in eV/Å; positive values fall back to 0.05 eV/Å |
| `POTIM` | `1.0` fs | MD time step |
| `TEBEG` | `300` | MD temperature (K) |
| `MDALGO` | `0` | `0` NVE · `1` Andersen · `2` Berendsen · `3` Langevin. NPT uses the MTK barostat at 1 bar |
| `NFREE` | `2` | Central differences |
| `LPHON_DISPERSION` | `.FALSE.` | Write the phonon band structure (`phonon_band.png`) |
| `PHON_DOS` | `0` | `> 0` writes the phonon DOS; mesh from `QPOINTS`/`KPOINTS` if present |
| `PHON_NEDOS`, `PHON_SIGMA` | `1000`, `0.001` | DOS grid points and smearing |

Phonons displace the `POSCAR` you give, so provide a supercell for a supercell phonon calculation. Elastic constants are fitted with [jochym/Elastic](https://github.com/jochym/Elastic) and written to `ELASTIC_Cij_GPa.dat`, `ELASTIC_Bij_GPa.dat` and `ELASTIC_fit_info.txt`.

</details>

---

## Physics checks before a long run

```bash
grace-check --poscar POSCAR --timestep 2 --temperature 800
```

A simulation can finish, look plausible and still be wrong. `grace-check` tests relations that every correct potential must obey, on your own structure: no change under translation, rotation or reordering of the atoms; zero net force; forces and stress that are the derivatives of the energy; no work around a closed loop; the same energy per atom in a doubled cell; and, in MD with your time step, a total energy that neither drifts nor fluctuates by more than 5 % of the kinetic-energy fluctuation. That last limit finds a time step that is too long before the run blows up: for a Li argyrodite with BH₄ groups at 300 K, 2 fs passes and 3 fs fails. It writes `check_report.txt` and returns exit code 1 on a failure, so a job script can stop there.

It tests consistency, not accuracy. For accuracy, compare with DFT or use the [uncertainty](#uncertainty-when-to-trust-the-model). The checks come from [Physics Tripwires](https://github.com/Asif-Iqbal-Bhatti/Catalyst_Fund_Physics_Tripwires).

---

## Barriers and diffusion

### Migration barriers

```bash
grace-neb --initial POSCAR_i --final POSCAR_f --images 5 --saddle    # barrier, saddle check, hop rate
grace-neb --folders . --committee GRACE-1L-OAM                       # start from VASP folders 00/ 01/ ...
```

`grace-neb` relaxes both endpoints, interpolates the path (IDPP), and converges a climbing-image NEB at fixed cell. It reports the forward and reverse barrier and warns when the path holds more than one hop or has no saddle. `--saddle` checks for exactly one imaginary mode and gives the Vineyard attempt frequency and hop rate. `--committee` recomputes the energies of the same path with other models, and `--calm` flags images outside the training data. The relaxed images are written to `neb_images/00, 01, ...`, ready to start a VASP NEB.

For a vacancy in a 32-site Cu cell, `GRACE-2L-OAM` gives 0.746 eV with one imaginary mode, and `GRACE-1L-OAM` 0.736 eV on the same path. The measured migration energy is about 0.70 eV.

### Diffusion and ionic conductivity

```bash
grace-diffusion --traj 600K/XDATCAR 800K/XDATCAR 1000K/XDATCAR --temperature 600 800 1000 \
                --species Li --timestep 2.0 --extrapolate 300
```

This gives the tracer diffusion coefficient, the ionic conductivity from the collective motion of the ions and from Nernst–Einstein, the Haven ratio, and with three or more temperatures the activation energy and the extrapolated conductivity.

<details>
<summary>Method, error bars and limits</summary>

- **MSD** averaged over all time origins, relative to the centre of mass of the host atoms, with unwrapped positions. The slope is fitted between 10 and 50 % of a block (`--fit_window`).
- **Error bars** are standard errors over independent blocks (`--blocks`, default 4) and enter the Arrhenius fit as weights.
- **Warnings** when D is below twice its error, when the ions move less than a hop in the fit window, or when the MSD is not linear in time. A few picoseconds of MD usually give all three.
- **Collective diffusion** averages over one quantity instead of over all ions, so it needs much longer runs than D*. When it is not resolved, use the Nernst–Einstein value.
- `--timestep` is the time between saved frames. The cell must be fixed (NVT or NVE).
- **Tests:** random walkers with a known D, conductivity and activation energy; ions that all move together give the exact Haven ratio 1/N.

</details>

---

## Heat and phase stability

```bash
grace-qha --poscar POSCAR --supercell 4 4 4                          # thermal expansion, Cp, B(T)
grace-qha --poscar POSCAR_alpha --compare POSCAR_beta --supercell 4 4 4 --tmax 600
```

`grace-qha` computes phonons at nine volumes and minimises the free energy at every temperature (quasi-harmonic approximation, zero-point motion included). With `--compare` it gives the free-energy difference of two phases, the transition temperature, and how far an error of 5 meV/atom would move it. `--pressure` works for both.

Tin changes from the grey (α) to the white (β) phase at 286 K. `GRACE-2L-OAM`, without any fitting to tin, gives 378 K, in about a minute on a laptop GPU.

<img src="docs/assets/qha_tin.png" alt="Thermal expansion and heat capacity of alpha tin, and the free energy of beta tin relative to alpha tin" width="780">

<details>
<summary>Checks and limits</summary>

- **Checks:** thermal expansion, bulk modulus and Cp agree with phonopy's own quasi-harmonic code; S = −dG/dT, V = dG/dP and B = −V dP/dV hold numerically.
- **Accuracy** follows the training functional: at 300 K the volume expansion is 79 × 10⁻⁶/K for Al and 41 × 10⁻⁶/K for MgO, above the measured values (about 69 and 31).
- **Imaginary phonons** at the relaxed volume are refused: such a phase has no harmonic free energy. Volumes where they appear are left out and counted.
- **Limits:** phonons change with volume only, so strongly anharmonic crystals and temperatures near melting are out of reach. There is no electronic free energy.

</details>

---

## Dislocations

```bash
grace-dislocation --poscar POSCAR --type screw --burgers 2.8 --relax                     # isotropic
grace-dislocation --poscar POSCAR --type edge  --burgers 2.8 --method anisotropic \
                  --elastic ELASTIC_Cij_GPa.dat                                          # Stroh
```

<details>
<summary>Method</summary>

| Method | Input | Displacement field |
|---|---|---|
| Isotropic Volterra | Poisson ratio ν | Screw: `u_z = b/2π·arctan2(y,x)` · Edge: Hirth & Lothe |
| Anisotropic Stroh | `ELASTIC_Cij_GPa.dat` (from `vasp-grace`, any crystal class) | 6×6 Stroh eigenvalue problem |

Dipoles (±b at ±Lx/4, the default) keep 3D periodicity; `--single` builds an isolated dislocation. Inspired by [atomsk](https://atomsk.univ-lille.fr), [atomman](https://github.com/usnistgov/atomman) and [E. Clouet's tools](https://emmanuel.clouet.free.fr).

</details>

---

## Condensed matter

The tools in `src/vasp_grace/condmat/` study what the lattice alone can tell you about electronic and phononic topology.

### Band-insulator verdict and chirality

```bash
grace-symmetry --poscar POSCAR                    # relax, phonons, verdict, chirality
grace-symmetry --poscar POSCAR --md 300 --handoff # add 300 K MD and VASP + SOC inputs
```

A nonmagnetic crystal can be a band insulator only if its electron count per primitive cell fits its space group (Watanabe, Po, Zaletel and Vishwanath, PRL 117, 096404 (2016)); `filling.py` applies that rule for all 230 space groups, with or without spin-orbit coupling (`--spinless`). The verdict is only as good as the space group, and `grace-symmetry` tests the space group with GRACE: after relaxation, along every soft phonon mode, and in the time-averaged structure at temperature. It also reports structural chirality and writes VASP + SOC inputs with an IrRep script for the DFT check.

<details>
<summary>Method and checks</summary>

1. **Relaxation** with the space group held fixed, then the verdict for the relaxed primitive cell.
2. **Soft phonons** at Γ and at the zone-boundary points of an n×n×n supercell. Each imaginary mode is followed into its distorted supercell (true phonon eigen-displacements, checked against F = −mω²u) and the rule is applied again. For degenerate modes the highest-symmetry direction is used. Zone-boundary modes multiply the cell and change the electron count: the Peierls / CDW route to opening a gap.
3. **Temperature** (`--md T`): the space group of the time-averaged structure, with a tolerance above its statistical noise. No space group is given when the average is too noisy or atoms diffuse.
4. **Chirality**: Sohncke-group test and the enantiomer's space group.
5. **CALM γ** on every structure for models with built-in uncertainty.
6. **DFT hand-off** (`--handoff`): the IrRep script reads `NELECT` from the SCF `OUTCAR` and extends the band window past the Fermi level.

| Structure (GRACE-2L-OAM) | Result |
|---|---|
| Si, Fd-3m | ν = 28 allowed; still Fd-3m on average at 300 K |
| Te, P3₁21 | ν = 156 allowed; chiral, enantiomer P3₂21 |
| SrIrO₃, Pnma | ν = 556 symmetry-enforced gapless; no soft modes at the checked q-points |
| SrTiO₃, cubic | ferroelectric Γ mode (−3.6 THz → R3m or Cm, depending on which direction of the threefold mode the solver returns) and octahedral-rotation R mode (−2.1 THz → R-3c, cell doubles) |
| Na, simple cubic (ν = 11) | soft X and M modes double the cell to P2₁/m and P4/nmm, where ν = 22 is still forbidden |

Limits: for degenerate soft modes the highest-symmetry subgroup can be missed (cubic SrTiO₃'s R mode gives R-3c rather than I4/mcm), and only q-points commensurate with the chosen supercell are checked.

</details>

### Phonon Weyl points

```bash
grace-topo-phonons --poscar POSCAR --node 0 0 0 --node 0.5 0.5 0.5   # charges at Γ and R
grace-topo-phonons --poscar POSCAR --search 10 --bands 3 8           # search the whole zone
grace-phonon-berry --poscar POSCAR --curvature                       # Berry curvature on a plane
```

`grace-topo-phonons` gives each phonon band crossing its topological charge, the Chern number on a small sphere around it: ±1 for a Weyl point, ±2 for a double-Weyl or spin-1 node, 0 for a crossing that is not a monopole. Results go to `phonon_nodes.dat`. For CoSi it finds the spin-1 nodes at Γ (|C| = 2) and the charge-2 fourfold nodes at R, the double-Weyl phonons reported by Zhang et al., PRL 120, 016401 (2018) and observed by Miao et al., PRL 121, 035302 (2018).

<details>
<summary>Method, checks and limits</summary>

- **Force constants** come from [phonopy](https://phonopy.github.io/phonopy/) when installed (`--fc phonopy`, the default then): symmetry-reduced displacements, projected onto the space group, and every dynamical matrix from phonopy's `get_dynamical_matrix_at_q`. Symmetry-related nodes are then exactly equivalent (for CoSi the gap at all 24 images of a Weyl node is 10⁻¹⁰ THz, against 0.03 THz with ASE finite differences). `--fc ase` uses ASE instead.
- **Chern numbers** use the gauge-invariant lattice method of Fukui, Hatsugai and Suzuki, J. Phys. Soc. Jpn. 74, 1674 (2005). A charge counts only when it is the same integer on spheres of radius r and r/2; otherwise the crossing is reported as unresolved (a nodal line or surface, or two nodes very close together), never as a Weyl point. For nodes where bands stay paired along lines (screw axes), the charge is read from the gaps between the pairs.
- **Search** (`--search N`): an N³ scan of the zone, refined with Nelder–Mead, plus the symmetry copies of every node (space-group rotations and time reversal). The charges in each gap must sum to zero over the zone (Nielsen–Ninomiya); the summary reports this per gap.
- **Checks:** analytic models give exactly ±1 (Weyl), ±2 (double Weyl), (+2, 0, −2) (spin-1), and a two-node lattice model is found complete with charges summing to zero. CoSi (a = 4.436 Å with GRACE-2L-OAM, 4.443 Å measured) gives |C| = 2 at Γ and charge 2 at R; generic Weyl points (±1) appear in symmetry-related sets with charges stable from r = 0.002 to 0.01 Å⁻¹. `grace-phonon-berry` gives exactly 0 for all 24 CoSi bands on the k_z = 0 plane, as time reversal requires.
- **Zone-wide balance:** with phonopy force constants, the symmetry copies of a node coincide with nodes found independently, so the balance is a real completeness check. For CoSi, gap 3|4 sums to zero with a 16³ search; a 10³ search misses one 12-member orbit and reports +12, and capping the refined gap minima at 60 per gap (`--max_seeds 60`, the old default) reports −12. If a gap does not close, search on a denser mesh or raise `--max_seeds`. In space groups with nodal surfaces (P2₁3 pairs bands across the zone faces) the gaps inside those pairs need not balance from point nodes alone. With `--fc ase` the copies sit 0.005–0.01 Å⁻¹ apart and the balance is unreliable.
- **Sign convention:** Bloch waves exp(+iq·R) (phonopy's), Berry connection A = i⟨u|∇u⟩, outward normal; the lower band of H = k·σ has C = +1. Both `--fc` backends use it.

</details>

### Chiral phonons

```bash
grace-chiral-phonons --poscar POSCAR --path GA --supercell 2 2 6     # helicity along Γ–A
grace-chiral-phonons --poscar POSCAR --q 0 0 0.25                    # every mode at one q
```

In a circular phonon the atoms orbit instead of oscillating along a line. `grace-chiral-phonons` computes the phonon angular momentum of every mode (Zhang and Niu, 2014 and 2015), in units of ħ, and plots the bands coloured by their helicity: the angular momentum along the propagation direction. The two mirror images of a chiral crystal have the same frequencies and opposite helicity.

For α-quartz with `GRACE-2L-OAM`, the mode at 3.0 THz and q = (0, 0, 0.275) has helicity +0.97 in P3₂21; the modes of P3₁21 have the opposite sign.

<img src="docs/assets/chiral_quartz.png" alt="Phonon bands of alpha-quartz from Gamma to A, coloured by helicity" width="520">

<details>
<summary>Limits</summary>

- **Supercell:** two-layer GRACE models couple atoms up to about 12 Å apart, so use many cells along the path. Quartz shows false imaginary modes between Γ and A with 3×3×3 and none with 2×2×6. The tool recognises this case and says so.
- **Degenerate modes** can be combined freely, so only non-degenerate modes are ranked. Degenerate pairs with ±h also occur in crystals that are not chiral.
- **Polar crystals:** there is no LO–TO splitting, because the potential has no Born charges.

</details>

### Light-driven structures

```bash
grace-light --poscar POSCAR                                          # pump every infrared mode
grace-light --poscar POSCAR --pol 1 0 0 --charges P=5 B=3 O=-2       # fixed polarization
```

A terahertz or mid-infrared pulse shakes one phonon. Because the crystal is anharmonic, the atoms then sit at displaced positions as long as the phonon oscillates, and the crystal can take a structure it does not have at rest. In 2025 an experiment made BPO₄, which is not chiral, left- or right-handed this way (Zeng et al.). `grace-light` predicts this for any crystal: which laser frequency to use, how far the atoms move for a given absorbed energy, the new space group, whether the crystal turns chiral, and a `POSCAR` of each driven structure to check with DFT.

For BPO₄, `GRACE-2L-OAM` finds that all four doubly degenerate infrared modes make the crystal chiral, most strongly at 26 THz. It also predicts a stronger effect in ZnGeP₂: 1.4 mÅ of handed displacement at 5.5 THz, against 0.5 mÅ in BPO₄ for the same absorbed energy (0.1 meV/Å³). A second model, `GRACE-2L-OMAT-large-ft-AM-fp64`, gives 1.2 and 0.5 mÅ. The ZnGeP₂ result is a prediction that has not been checked with DFT.

<details>
<summary>Method, checks and limits</summary>

- **Method:** three force calls per pumped mode give its cubic coupling to all other modes. Only the primitive cell is needed, so a small crystal takes seconds. The absorbed energy fixes the amplitude, so no Born charges are needed.
- **Handedness** is the part of the displacement that changes sign under every mirror and rotoinversion of the crystal. Crystals with inversion symmetry cannot get one, and neither can zinc blende.
- **Against molecular dynamics:** in a model crystal with one phonon set in motion, the time-averaged handed displacement agrees with the prediction within 0.1 %.
- **Against DFT:** for BPO₄, the 16 couplings of Zhu et al. have the right signs relative to each other, and a typical error of a factor of 1.5 (2.7 at worst), with no fine-tuning. One angle per pumped mode was fitted in this comparison: it is the direction that light along the a axis drives, and it needs Born charges, which the potential does not have. Treat displacements as good to about a factor of two, and check a promising case with DFT.
- **Limits:** fixed cell, cubic coupling only, one mode pumped on resonance, no electronic excitation. How well light couples to a mode needs Born charges from DFT. The tool warns about soft modes, strong higher-order terms and too large amplitudes.

</details>

### Crystals as computers

```bash
grace-compute --poscar POSCAR                 # what can this crystal compute, and where is the answer?
grace-compute --poscar POSCAR --verify        # also check against dynamics on the potential itself
```

Send bits into a crystal as terahertz pulses, with the sign of the field as 0 or 1. The atoms remember earlier pulses for as long as they ring, and the anharmonic coupling between vibrations multiplies them. The answer of a logic operation can then be read from how the atoms move, with fixed weights. This is reservoir computing, with the lattice as the computer. `grace-compute` tells you what a given crystal can compute this way, which vibration to read, and what its symmetry forbids. The closest work we found is a chip that computes with phonons and magnons (Yaremkevich et al. 2023); we found no published tool that predicts the logic of a crystal lattice from its structure.

**Symmetry sets selection rules for logic.** If a symmetry of the crystal reverses the driven vibration, every other vibration is even or odd under it. Even ones can hold XOR but no memory of single bits or majority votes; odd ones the reverse. The space group alone decides which vibration can hold which answer, before any calculation. MgO has no even vibration, so this scheme cannot make it compute XOR, however strong the light.

In BPO₄, light at 26.3 THz gives the XOR of two successive pulses with 96 % accuracy, read from the single vibration at 26.0 THz, at 2 Tbit/s. Every vibration that solves XOR is one that symmetry allows (+):

<img src="docs/assets/compute_bpo4.png" alt="Accuracy of XOR in BPO4 for each light frequency and each vibration that is read; only vibrations marked even by symmetry solve it" width="640">

Accuracy of XOR read from the best single vibration (50 % is a guess), for three lifetimes of the vibrations. `GRACE-2L-OAM`, 1 meV per atom and pulse, 0.1 mÅ noise:

| Crystal | Space group | Quality factor 25 | 50 | 100 |
|---|---|---|---|---|
| BPO₄ | I-4 | 97 % | 95 % | 85 % |
| PbTiO₃ | P4mm | 97 % | 91 % | 81 % |
| BaTiO₃ | R3m | 99 % | 88 % | 73 % |
| AlN | P6₃mc | 96 % | 88 % | 77 % |
| ZnO | P6₃mc | 97 % | 82 % | 77 % |
| ZnGeP₂ | I-42d | 90 % | 80 % | 73 % |
| CaF₂ | Fm-3m | 84 % | 79 % | 70 % |
| Te | P3₁21 | 78 % | 73 % | 67 % |
| GeTe | R3m | 78 % | 72 % | 64 % |
| ZnS | F-43m | 81 % | 71 % | 63 % |
| Bi₂Se₃ | R-3m | 77 % | 70 % | 66 % |
| MgO | Fm-3m | forbidden | forbidden | forbidden |

The top four at quality factor 100 are also among the top five at the other two; the order in between changes with the lifetime.

<details>
<summary>Method, checks and limits</summary>

- **Method:** all cubic and quartic couplings between the vibrations at Γ come from GRACE forces on the primitive cell. The equations of motion are then solved for random bits, and a linear readout is trained on one part of the bits and scored on the rest.
- **The rule is exact:** in a model crystal, reversing all bits reverses the odd vibrations and leaves the even ones unchanged to 10⁻¹⁴. In the 12 crystals above no vibration broke it.
- **Control:** without the anharmonic couplings the same crystal keeps its memory, and XOR drops to a guess.
- **Against the potential itself** (`--verify`): the driven vibration agrees within 0.2–15 % (0.2 % for BPO₄) and the others mostly within 2–16 %. The exception is PbTiO₃, where the others are off by 37 %; its answer is read from the driven vibration, which is right within 1 % (quality factor 50).
- **Scatter:** ±0.5 % between random seeds for BPO₄.
- **AND and OR** are not listed, because memory and a threshold are enough for them; they do not test the crystal.
- **Limits:** the lit volume moves as one (Γ only, fixed cell), at low temperature. Damping is an input, the same quality factor for every mode. The heat of a long pulse train must be removed. How strong the light must be needs Born charges. These are predictions; nobody has measured this yet, as far as we know.

</details>

### Phonon nodes versus temperature

```bash
grace-topo-phonons --poscar POSCAR --node 0 0 0 --node 0.5 0.5 0.5 \
    --temperature 100 300 600                            # follow the Γ and R nodes
grace-topo-phonons --poscar POSCAR --search 16 --bands 3 3 \
    --temperature 100 300 600                            # follow every Weyl point found
```

`--temperature` replaces the harmonic force constants by effective ones fitted from GRACE molecular dynamics at each T, the idea of the temperature-dependent effective potential (TDEP) method of Hellman et al., Phys. Rev. B 87, 104111 (2013); the fit is done by phonopy with [symfc](https://github.com/symfc/symfc) (A. Seko and A. Togo, Phys. Rev. B 110, 214302 (2024)). Every node is then followed from 0 K, its charge recomputed, and annihilation, merging and new nodes are reported. Results go to `weyl_trajectories.dat`, `phonon_topo_vs_T.txt`, `phonon_nodes_T<T>.dat` and `weyl_nodes_vs_T.png`. phonopy and symfc come with the `condmat` extra.

<details>
<summary>Method, checks and limits</summary>

- **Effective force constants:** NPT MD (zero pressure) gives the average cell at T; NVT MD in phonopy's supercell of that cell gives `--md_snapshots` displacement–force pairs (default 150, 200 fs apart). The time-averaged structure, symmetrized back onto the space group, is the reference, so Wyckoff parameters can move with T. Displacements and forces are centred over the snapshots before the fit, which removes a static offset between the reference and the true mean (`static_offset` in the output; it should sit at the noise level, about 1/√N for N snapshots). Two more fits, from each half of the snapshots, give the error bars.
- **Tracking:** nodes pinned by symmetry (`--node`) are matched one-to-one at each T by eigenvector overlap, since bands reorder as frequencies shift. Other nodes are re-converged from their previous position. A node with another node inside its charge sphere is reported as annihilated (charge 0 next to an opposite charge), merged (it landed on another node) or unresolved; a node with charge 0 and nothing inside the sphere has vanished. With `--search`, the zone is searched again at the highest T for new nodes.
- **Checks (CoSi, 3×3×3, GRACE-2L-OAM):** at 100 K the effective frequencies at Γ, R, X, M and a generic q are within 0.05–0.10 THz of harmonic, a uniform softening that matches the thermal expansion. All Γ and R nodes soften monotonically to 600 K and keep charge 2, with three MD seeds and also with GRACE-2L-OMAT-large-ft-AM-fp64. The half-run error bars match the scatter between MD seeds. Runs and scripts are in [`validation/`](validation/README.md).
- **Limits:** the MD is classical, so there is no zero-point motion and low-T results approach the harmonic force constants, not the quantum ground state. Effective harmonic force constants describe the average lattice, not phonon lifetimes. Generic Weyl points that lie within a few hundredths of 1/Å of each other are not resolved once they move by as much at higher T: in CoSi the gap-3|4 Weyl points reorganize between 300 and 600 K in a way that changes with the MD seed. Two GRACE models also differ by as much as the whole 0–600 K softening (2–4 %), so compare temperatures within one model, and treat absolute frequencies with the accuracy of the model. TDEP itself is a separate code (F. Knoop et al., J. Open Source Softw. 9, 6150 (2024)); vasp-grace does not use it.

</details>

### Phonon nodes under pressure, strain, and across models

```bash
grace-topo-phonons --poscar POSCAR --node 0 0 0 --node 0.5 0.5 0.5 --search 16 --bands 3 3 \
    --pressure 5 10 20 40                    # GPa, relaxed at each pressure
grace-topo-phonons --poscar POSCAR --node 0 0 0 --node 0.5 0.5 0.5 --search 16 --bands 3 3 \
    --strain 0.005 0.01 0.02                 # uniaxial along z (--strain_axis)
grace-topo-phonons --poscar POSCAR --node 0 0 0 --node 0.5 0.5 0.5 --search 16 --bands 3 3 \
    --committee GRACE-2L-OMAT-large-ft-AM-fp64 GRACE-1L-OAM   # same nodes with other models
```

The nodes found for `--model` (POSCAR relaxed with it) are followed along a path, with the same tracking as `--temperature`: annihilation, merging, vanishing, charge changes and, with `--search`, new nodes at the last point are reported. `--pressure` relaxes cell and positions at each hydrostatic pressure, space group kept. `--strain` holds one Cartesian axis at the given strain and relaxes the other two and the positions (uniaxial stress); the strain lowers the symmetry, so multiplets pinned by the cubic symmetry can split (reported as lost) or emit Weyl points (found by the new-node search). `--committee` relaxes the structure with each model, re-converges every reference node from its reference position, and tabulates per node how many models find it with the same charge, the spread of its frequency and its largest shift: an uncertainty on the topology that comes from the choice of model. Outputs: `nodes_vs_P.dat`, `nodes_vs_strain.dat`, `nodes_committee.dat` and the matching `phonon_topo_*.txt` summaries and plots.

Force constants along these paths are harmonic (finite displacements of each relaxed structure), so there are no error bars from sampling; the uncertainty is the model's, which `--committee` estimates.

Take small steps along a path. Each node is re-converged from its position at the previous point, so a step that moves nodes by more than the distance to their neighbours makes them land on another node; this is reported as "merged", not as physics. For CoSi, 0 → 5 GPa in one step loses 30 of 82 Weyl points this way; with steps of 1 GPa no node merges up to 40 GPa, and with steps of 0.1 % strain only 3 do (at −1.8 %). A point takes about 30 s on a GPU. Merged nodes are reported, so check the summary before reading a trajectory as physics.

---

## What a potential can and cannot tell you

GRACE models the energy surface of the nuclei: energies, forces and stresses.

| In reach | Needs DFT |
|---|---|
| Structures, relaxations, equations of state | Electronic band structures and their topology (Z₂, Chern) |
| Phonons, elastic constants, lattice instabilities | Electron–phonon coupling and superconducting T<sub>c</sub> |
| Diffusion, ion hopping, thermal conductivity | Magnetism |
| Defects, dislocations, grain boundaries, twisted bilayers | Energy differences below a few meV/atom without fine-tuning |
| Phonon topology and structural chirality | |

Use vasp-grace to screen and pre-relax structures, then hand them to VASP, Wannier90 or EPW (`grace-symmetry --handoff` writes the inputs).

---

## Further reading

New to topology in condensed matter? These cover the ideas behind the condensed-matter tools: Berry phases, Chern numbers, Weyl points and symmetry-protected band crossings.

- **[Topology in condensed matter: tying quantum knots](https://topocondmat.org/)**: a free online course with lecture notes, videos and interactive code.
- **B. A. Bernevig with T. L. Hughes, *Topological Insulators and Topological Superconductors*** (Princeton University Press, 2013): a graduate textbook.
- **S. M. Girvin and K. Yang, *[Modern Condensed Matter Physics](https://www.cambridge.org/highereducation/books/modern-condensed-matter-physics/F0A27AC5DEA8A40EA6EA5D727ED8B14E)*** (Cambridge University Press, 2019): a graduate textbook covering lattice dynamics and phonons, band theory, Berry phases and topological phases.

---

## Roadmap

- **Phonon surface states** from surface Green's functions.
- **Allen–Dynes T<sub>c</sub> helper** combining DFT α²F(ω) or λ with GRACE phonons.

Suggestions and pull requests are welcome in the [issue tracker](https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential/issues).

---

## Project layout and tests

<details>
<summary>Repository layout</summary>

```
vasp-grace-tensorpotential/
├── src/vasp_grace/
│   ├── calculator.py           shared GRACE model loader, CALM uncertainty
│   ├── main.py                 vasp-grace (VASP drop-in)
│   ├── check.py                grace-check
│   ├── active_learning.py      grace-active-learning
│   ├── finetune.py             grace-finetune
│   ├── montecarlo.py           grace-mc
│   ├── dislocation.py          grace-dislocation
│   ├── neb.py                  grace-neb
│   ├── diffusion.py            grace-diffusion
│   ├── lihopping.py            grace-lihopping
│   ├── qha.py                  grace-qha
│   ├── thermal_conductivity.py grace-kappa
│   └── condmat/
│       ├── symmetry_stability.py   grace-symmetry
│       ├── filling.py             band-insulator filling rule
│       ├── chirality.py
│       ├── topological_phonons.py  grace-topo-phonons
│       ├── phonon_berry.py         grace-phonon-berry
│       ├── chiral_phonons.py       grace-chiral-phonons
│       ├── light.py                grace-light
│       ├── compute.py              grace-compute
│       ├── phonon_tools.py         eigen-solver, Chern numbers, node search, phonopy backend
│       ├── topology.py             grace-topology
│       └── moire.py                grace-moire
├── examples/quickstart.py      interactive marimo notebook
├── docs/                       website (GitHub Pages) and logo
└── tests/test_modules.py       test suite
```

</details>

```bash
python tests/test_modules.py
```

The tests that need no GRACE model also run on GitHub for every push, with the oldest supported dependencies and with the newest.

The suite checks every module's syntax and `--help`, runs the structure-only tools, and with `tensorpotential` installed runs GRACE end to end, including analytic Chern-number models and CoSi phonon topology.

---

## Citation

```bibtex
@software{bhatti_vasp_grace_2026,
  author = {Bhatti, Asif Iqbal},
  title  = {{vasp-grace-tensorpotential}: A Python toolkit interfacing GRACE machine learning interatomic potentials with VASP workflows for solid-state dynamics, defect analysis, and topological phonon characterisation},
  year   = {2026},
  url    = {https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential},
  note   = {Version 2.3.0}
}
```

<details>
<summary>Please also cite the methods you use</summary>

- Bochkarev, A., Lysogorskiy, Y. & Drautz, R. Graph atomic cluster expansion for semilocal interactions beyond equivariant message passing. *Phys. Rev. X* **14**, 021036 (2024). https://doi.org/10.1103/PhysRevX.14.021036
- Bochkarev, A. *et al.* Efficient parametrization of the atomic cluster expansion. *Phys. Rev. Mater.* **6**, 013804 (2022). https://doi.org/10.1103/PhysRevMaterials.6.013804
- Larsen, A. H. *et al.* The atomic simulation environment. *J. Phys.: Condens. Matter* **29**, 273002 (2017). https://doi.org/10.1088/1361-648X/aa680e
- Togo, A., Chaput, L., Tadano, T. & Tanaka, I. Implementation strategies in phonopy and phono3py. *J. Phys.: Condens. Matter* **35**, 353001 (2023). https://doi.org/10.1088/1361-648X/acd831 (phonon topology tools)
- Fukui, T., Hatsugai, Y. & Suzuki, H. Chern numbers in discretized Brillouin zone. *J. Phys. Soc. Jpn.* **74**, 1674 (2005). https://doi.org/10.1143/JPSJ.74.1674 (Chern numbers)
- Watanabe, H., Po, H. C., Zaletel, M. P. & Vishwanath, A. Filling-enforced gaplessness in band structures of the 230 space groups. *Phys. Rev. Lett.* **117**, 096404 (2016). https://doi.org/10.1103/PhysRevLett.117.096404 (`grace-symmetry`)
- Müller-Plathe, F. A simple nonequilibrium molecular dynamics method for calculating the thermal conductivity. *J. Chem. Phys.* **106**, 6082 (1997). https://doi.org/10.1063/1.473271 (`grace-kappa`)
- Henkelman, G., Uberuaga, B. P. & Jónsson, H. A climbing image nudged elastic band method for finding saddle points and minimum energy paths. *J. Chem. Phys.* **113**, 9901 (2000). https://doi.org/10.1063/1.1329672 (`grace-neb`)
- Zhang, L. & Niu, Q. Angular momentum of phonons and the Einstein–de Haas effect. *Phys. Rev. Lett.* **112**, 085503 (2014). https://doi.org/10.1103/PhysRevLett.112.085503 (`grace-chiral-phonons`)
- Först, M. et al. Nonlinear phononics as an ultrafast route to lattice control. *Nat. Phys.* **7**, 854–856 (2011). https://doi.org/10.1038/nphys2055 (`grace-light`)
- Romao, C. P. & Juraschek, D. M. Phonon-induced geometric chirality. *ACS Nano* **18**, 29550–29557 (2024). https://doi.org/10.1021/acsnano.4c05978 (`grace-light`)
- Zeng, Z. et al. Photo-induced chirality in a nonchiral crystal. *Science* **387**, 431–436 (2025). https://doi.org/10.1126/science.adr4713 (`grace-light`)
- Jaeger, H. & Haas, H. Harnessing nonlinearity: predicting chaotic systems and saving energy in wireless communication. *Science* **304**, 78–80 (2004). https://doi.org/10.1126/science.1091277 (reservoir computing, `grace-compute`)
- Yaremkevich, D. D. et al. On-chip phonon-magnon reservoir for neuromorphic computing. *Nat. Commun.* **14**, 8296 (2023). https://doi.org/10.1038/s41467-023-43891-y (`grace-compute`)
- Dambre, J. et al. Information processing capacity of dynamical systems. *Sci. Rep.* **2**, 514 (2012). https://doi.org/10.1038/srep00514 (`grace-compute`)
- Zhu et al. (2026), arXiv:2606.31356 (BPO₄ couplings used to check `grace-light`)

</details>

If this work is useful to you, a star and a citation are much appreciated.

---

## License

MIT. See [LICENSE](LICENSE).
