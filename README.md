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

**Run your VASP inputs without waiting for DFT.** vasp-grace reads your `POSCAR` and `INCAR`, replaces the DFT step with a [GRACE](https://doi.org/10.1103/PhysRevX.14.021036) machine-learning potential, and writes `OUTCAR` and `CONTCAR` as VASP does. No VASP licence is needed.

It also comes with 21 tools for barriers, diffusion, thermal properties, phonons and more.

## 1. Install

```bash
git clone https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential
cd vasp-grace-tensorpotential
pip install -e ".[condmat]"
```

You need Python 3.11 or newer. A GPU helps but is not required. The model downloads itself on first use.

## 2. Run your first calculation

Take your usual `POSCAR` and write this `INCAR`:

```
GRACE_MODEL = GRACE-2L-OMAT
IBRION = 2
ISIF   = 3
NSW    = 200
EDIFFG = -0.01
```

Then, in the same folder:

```bash
vasp-grace
```

The relaxed structure is in `CONTCAR`, the energies and forces in `OUTCAR`. Molecular dynamics, phonons and elastic constants work the same way: [which INCAR tags to set](docs/guide/vasp.md).

## 3. Pick a tool

Each tool is one command that starts from a structure file. Add `--help` to see its options.

**Start here**

| I want to… | Command | Guide |
|---|---|---|
| Check that the model behaves on my structure | `grace-check` | [Checks](docs/guide/vasp.md#physics-checks-before-a-long-run) |
| Train the model on my own VASP runs | `grace-finetune` | [Models](docs/guide/models.md#fine-tuning-on-your-vasp-runs) |
| Find structures that the model does not know | `grace-active-learning` | [Models](docs/guide/models.md#uncertainty-when-to-trust-the-model) |

**Atoms that move**

| I want to… | Command | Guide |
|---|---|---|
| Get the energy barrier of a jump | `grace-neb` | [Barriers](docs/guide/transport.md#migration-barriers) |
| Get diffusion and ionic conductivity from MD | `grace-diffusion` | [Diffusion](docs/guide/transport.md#diffusion-and-ionic-conductivity) |
| See single ion jumps in MD | `grace-lihopping` | `--help` |
| Mix or swap atoms on sites (Monte Carlo) | `grace-mc` | [Models](docs/guide/models.md#uncertainty-when-to-trust-the-model) |

**Heat**

| I want to… | Command | Guide |
|---|---|---|
| Get thermal expansion, heat capacity or a phase transition temperature | `grace-qha` | [Heat](docs/guide/transport.md#heat-and-phase-stability) |
| Get the thermal conductivity | `grace-kappa` | `--help` |

**Build and compare structures**

| I want to… | Command | Guide |
|---|---|---|
| Build a dislocation | `grace-dislocation` | [Dislocations](docs/guide/dislocations.md) |
| Build a twisted bilayer | `grace-moire` | `--help` |
| Correct the model with a few measured numbers, no DFT | `grace-calibrate` | [Calibrate](docs/guide/calibrate.md) |
| Find the measurement that tells candidate structures apart | `grace-distinguish` | [Distinguish](docs/guide/distinguish.md) |
| Compare disordered structures by their shape | `grace-topology` | `--help` |

**Phonons and symmetry**

| I want to… | Command | Guide |
|---|---|---|
| Know if a crystal can be an insulator, and if it is stable | `grace-symmetry` | [Symmetry](docs/guide/phonons.md#band-insulator-verdict-and-chirality) |
| Find Weyl points, also with temperature or pressure | `grace-topo-phonons` | [Weyl points](docs/guide/phonons.md#phonon-weyl-points) |
| Compute Zak phases and Berry curvature | `grace-phonon-berry` | [Weyl points](docs/guide/phonons.md#phonon-weyl-points) |
| Find vibrations that rotate (chiral phonons) | `grace-chiral-phonons` | [Chiral phonons](docs/guide/phonons.md#chiral-phonons) |

**Light on crystals**

| I want to… | Command | Guide |
|---|---|---|
| See how a laser pulse changes a crystal | `grace-light` | [Light](docs/guide/light.md#light-driven-structures) |
| Find vibrations whose motion has more symmetry than any snapshot | `grace-choreography` | [Dances](docs/guide/choreography.md) |
| See which logic a crystal can compute with light pulses | `grace-compute` | [Computing](docs/guide/light.md#crystals-as-computers) |

## Can I trust the result?

The model knows energies and forces, not electrons. Use it to screen and prepare structures, then confirm what matters with DFT.

| Works well | Use DFT instead |
|---|---|
| Relaxation, phonons, elastic constants | Band structures and band gaps |
| Diffusion, barriers, thermal properties | Magnetism, superconductivity |
| Defects, dislocations, bilayers | Energy differences of a few meV per atom |

Not sure about your material? Run `grace-check`, then compare a few structures with DFT. [More on limits](docs/guide/models.md#what-a-potential-can-and-cannot-tell-you)

## More help

- [All guides](docs/guide/README.md): one page per topic, with examples, methods and error bars
- [User and code manual](docs/manual/vasp-grace-manual.pdf) (PDF): every command, its workflow as a diagram, all options
- [Which GRACE model should I use?](docs/guide/models.md#choosing-a-grace-model) If unsure, keep the default
- Try it interactively: `pip install -e ".[examples]"`, then `marimo edit examples/quickstart.py`
- Something wrong or missing? [Open an issue](https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential/issues)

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

Please also cite [the methods behind the tools you use](docs/guide/references.md). License: [MIT](LICENSE).
