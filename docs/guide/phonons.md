[← All guides](README.md) · [Main page](../../README.md)

# Phonons and symmetry

Insulator check, chirality, Weyl points and chiral phonons.

The tools in `src/vasp_grace/condmat/` study what the lattice alone can tell you about electronic and phononic topology.

## Band-insulator verdict and chirality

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

## Phonon Weyl points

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

## Chiral phonons

```bash
grace-chiral-phonons --poscar POSCAR --path GA --supercell 2 2 6     # helicity along Γ–A
grace-chiral-phonons --poscar POSCAR --q 0 0 0.25                    # every mode at one q
```

In a circular phonon the atoms orbit instead of oscillating along a line. `grace-chiral-phonons` computes the phonon angular momentum of every mode (Zhang and Niu, 2014 and 2015), in units of ħ, and plots the bands coloured by their helicity: the angular momentum along the propagation direction. The two mirror images of a chiral crystal have the same frequencies and opposite helicity.

For α-quartz with `GRACE-2L-OAM`, the mode at 3.0 THz and q = (0, 0, 0.275) has helicity +0.97 in P3₂21; the modes of P3₁21 have the opposite sign.

<img src="../assets/chiral_quartz.png" alt="Phonon bands of alpha-quartz from Gamma to A, coloured by helicity" width="520">

<details>
<summary>Limits</summary>

- **Supercell:** two-layer GRACE models couple atoms up to about 12 Å apart, so use many cells along the path. Quartz shows false imaginary modes between Γ and A with 3×3×3 and none with 2×2×6. The tool recognises this case and says so.
- **Degenerate modes** can be combined freely, so only non-degenerate modes are ranked. Degenerate pairs with ±h also occur in crystals that are not chiral.
- **Polar crystals:** there is no LO–TO splitting, because the potential has no Born charges.

</details>

## Phonon nodes versus temperature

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
- **Checks (CoSi, 3×3×3, GRACE-2L-OAM):** at 100 K the effective frequencies at Γ, R, X, M and a generic q are within 0.05–0.10 THz of harmonic, a uniform softening that matches the thermal expansion. All Γ and R nodes soften monotonically to 600 K and keep charge 2, with three MD seeds and also with GRACE-2L-OMAT-large-ft-AM-fp64. The half-run error bars match the scatter between MD seeds. Runs and scripts are in [`validation/`](../../validation/README.md).
- **Limits:** the MD is classical, so there is no zero-point motion and low-T results approach the harmonic force constants, not the quantum ground state. Effective harmonic force constants describe the average lattice, not phonon lifetimes. Generic Weyl points that lie within a few hundredths of 1/Å of each other are not resolved once they move by as much at higher T: in CoSi the gap-3|4 Weyl points reorganize between 300 and 600 K in a way that changes with the MD seed. Two GRACE models also differ by as much as the whole 0–600 K softening (2–4 %), so compare temperatures within one model, and treat absolute frequencies with the accuracy of the model. TDEP itself is a separate code (F. Knoop et al., J. Open Source Softw. 9, 6150 (2024)); vasp-grace does not use it.

</details>

## Phonon nodes under pressure, strain, and across models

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

## Further reading

New to topology in condensed matter? These cover the ideas behind the condensed-matter tools: Berry phases, Chern numbers, Weyl points and symmetry-protected band crossings.

- **[Topology in condensed matter: tying quantum knots](https://topocondmat.org/)**: a free online course with lecture notes, videos and interactive code.
- **B. A. Bernevig with T. L. Hughes, *Topological Insulators and Topological Superconductors*** (Princeton University Press, 2013): a graduate textbook.
- **S. M. Girvin and K. Yang, *[Modern Condensed Matter Physics](https://www.cambridge.org/highereducation/books/modern-condensed-matter-physics/F0A27AC5DEA8A40EA6EA5D727ED8B14E)*** (Cambridge University Press, 2019): a graduate textbook covering lattice dynamics and phonons, band theory, Berry phases and topological phases.
