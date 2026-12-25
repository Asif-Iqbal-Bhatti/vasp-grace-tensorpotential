[← All guides](README.md) · [Main page](../../README.md)

# Running VASP inputs

Which INCAR tags work, and how to check a model before a long run.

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

For phonons, give the unit cell: `vasp-grace` repeats the `POSCAR` 3×3×3 itself. Finished displacements are kept in `phonon/` and used again only for the same crystal, model and settings. Elastic constants come from the stress at strains of ±0.5 %, for any crystal class and orientation of the cell. All 21 are written to `ELASTIC_Cij_GPa.dat`, along x, y, z of the `POSCAR`; `ELASTIC_fit_info.txt` tells the noise and whether the crystal is stable.

</details>

## Physics checks before a long run

```bash
grace-check --poscar POSCAR --timestep 2 --temperature 800
```

A simulation can finish, look plausible and still be wrong. `grace-check` tests relations that every correct potential must obey, on your own structure: no change under translation, rotation or reordering of the atoms; zero net force; forces and stress that are the derivatives of the energy; no work around a closed loop; the same energy per atom in a doubled cell; and, in MD with your time step, a total energy that neither drifts nor fluctuates by more than 5 % of the kinetic-energy fluctuation. That last limit finds a time step that is too long before the run blows up: for a Li argyrodite with BH₄ groups at 300 K, 2 fs passes and 3 fs fails. It writes `check_report.txt` and returns exit code 1 on a failure, so a job script can stop there.

It tests consistency, not accuracy. For accuracy, compare with DFT or use the [uncertainty](models.md#uncertainty-when-to-trust-the-model). The checks come from [Physics Tripwires](https://github.com/Asif-Iqbal-Bhatti/Catalyst_Fund_Physics_Tripwires).
