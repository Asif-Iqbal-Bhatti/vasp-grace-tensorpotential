[← All guides](README.md) · [Main page](../../README.md)

# Light on crystals

Laser-driven structures, and crystals that compute.

## Light-driven structures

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

## Crystals as computers

```bash
grace-compute --poscar POSCAR                 # what can this crystal compute, and where is the answer?
grace-compute --poscar POSCAR --verify        # also check against dynamics on the potential itself
```

Send bits into a crystal as terahertz pulses, with the sign of the field as 0 or 1. The atoms remember earlier pulses for as long as they ring, and the anharmonic coupling between vibrations multiplies them. The answer of a logic operation can then be read from how the atoms move, with fixed weights. This is reservoir computing, with the lattice as the computer. `grace-compute` tells you what a given crystal can compute this way, which vibration to read, and what its symmetry forbids. The closest work we found is a chip that computes with phonons and magnons (Yaremkevich et al. 2023); we found no published tool that predicts the logic of a crystal lattice from its structure.

**Symmetry sets selection rules for logic.** If a symmetry of the crystal reverses the driven vibration, every other vibration is even or odd under it. Even ones can hold XOR but no memory of single bits or majority votes; odd ones the reverse. The space group alone decides which vibration can hold which answer, before any calculation. MgO has no even vibration, so this scheme cannot make it compute XOR, however strong the light.

In BPO₄, light at 26.3 THz gives the XOR of two successive pulses with 96 % accuracy, read from the single vibration at 26.0 THz, at 2 Tbit/s. Every vibration that solves XOR is one that symmetry allows (+):

<img src="../assets/compute_bpo4.png" alt="Accuracy of XOR in BPO4 for each light frequency and each vibration that is read; only vibrations marked even by symmetry solve it" width="640">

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
