[← All guides](README.md) · [Main page](../../README.md)

# Development

Optional extras, code layout, tests and plans.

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

## How it fits together

The [manual](../manual/vasp-grace-manual.pdf) shows the workflow of every part in diagrams. To rebuild it: `latexmk -lualatex vasp-grace-manual.tex` in `docs/manual/`.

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
 calibrate         qha                     grace-compute       logic with light pulses
 distinguish                               grace-choreography  order that lies in the motion
 dislocation                               grace-topology      persistent homology
                                           grace-moire         twisted bilayers
```

Outputs feed each other. For example, `vasp-grace` with `IBRION = 6, ISIF = 3` writes the elastic tensor that `grace-dislocation --method anisotropic --elastic ELASTIC_Cij_GPa.dat` reads.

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
│   ├── distinguish.py          grace-distinguish
│   ├── calibrate.py            grace-calibrate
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
│       ├── choreography.py         grace-choreography
│       ├── compute.py              grace-compute
│       ├── phonon_tools.py         eigen-solver, Chern numbers, node search, phonopy backend
│       ├── topology.py             grace-topology
│       └── moire.py                grace-moire
├── examples/quickstart.py      interactive marimo notebook
├── docs/                       website (GitHub Pages), guides, manual (LaTeX and PDF)
└── tests/test_modules.py       test suite
```

</details>

```bash
python tests/test_modules.py
```

The tests that need no GRACE model also run on GitHub for every push, with the oldest supported dependencies and with the newest.

The suite checks every module's syntax and `--help`, runs the structure-only tools, and with `tensorpotential` installed runs GRACE end to end, including analytic Chern-number models and CoSi phonon topology.

## Roadmap

- **Phonon surface states** from surface Green's functions.
- **Allen–Dynes T<sub>c</sub> helper** combining DFT α²F(ω) or λ with GRACE phonons.

Suggestions and pull requests are welcome in the [issue tracker](https://github.com/Asif-Iqbal-Bhatti/vasp-grace-tensorpotential/issues).
