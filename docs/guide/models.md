[← All guides](README.md) · [Main page](../../README.md)

# Models, trust and training

Choose a model, find out when it is unsure, train it on your data, and know its limits.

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

Both write the flagged structures to `flagged/`. The uncertainties are in `uncertainty_log.dat` (`grace-active-learning`) and `MC_energies.dat` (`grace-mc`). Example: on the 108-atom argyrodite cell in `tests/POSCAR` with `GRACE-2L-OMAT-medium-base`, max γ is 0.85 for the relaxed cell and 1.50 and 3.51 after random displacements of 0.3 and 0.6 Å, so only the distorted cells are flagged. In Python, `load_calculator(name, uq=True)` from `vasp_grace.calculator` gives per-atom γ in `calc.results["gamma"]`.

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
