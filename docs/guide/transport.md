[← All guides](README.md) · [Main page](../../README.md)

# Barriers, diffusion and heat

Migration barriers, diffusion from MD, and thermal properties.

## Migration barriers

```bash
grace-neb --initial POSCAR_i --final POSCAR_f --images 5 --saddle    # barrier, saddle check, hop rate
grace-neb --folders . --committee GRACE-1L-OAM                       # start from VASP folders 00/ 01/ ...
```

`grace-neb` relaxes both endpoints, interpolates the path (IDPP), and converges a climbing-image NEB at fixed cell. It reports the forward and reverse barrier and warns when the path holds more than one hop or has no saddle. `--saddle` checks for exactly one imaginary mode and gives the Vineyard attempt frequency and hop rate. `--committee` recomputes the energies of the same path with other models, and `--calm` flags images outside the training data. The relaxed images are written to `neb_images/00, 01, ...`, ready to start a VASP NEB.

For a vacancy in a 32-site Cu cell, `GRACE-2L-OAM` gives 0.746 eV with one imaginary mode, and `GRACE-1L-OAM` 0.736 eV on the same path. The measured migration energy is about 0.70 eV.

## Diffusion and ionic conductivity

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

## Heat and phase stability

```bash
grace-qha --poscar POSCAR --supercell 4 4 4                          # thermal expansion, Cp, B(T)
grace-qha --poscar POSCAR_alpha --compare POSCAR_beta --supercell 4 4 4 --tmax 600
```

`grace-qha` computes phonons at nine volumes and minimises the free energy at every temperature (quasi-harmonic approximation, zero-point motion included). With `--compare` it gives the free-energy difference of two phases, the transition temperature, and how far an error of 5 meV/atom would move it. `--pressure` works for both.

Tin changes from the grey (α) to the white (β) phase at 286 K. `GRACE-2L-OAM`, without any fitting to tin, gives 378 K, in about a minute on a laptop GPU.

<img src="../assets/qha_tin.png" alt="Thermal expansion and heat capacity of alpha tin, and the free energy of beta tin relative to alpha tin" width="780">

<details>
<summary>Checks and limits</summary>

- **Checks:** thermal expansion, bulk modulus and Cp agree with phonopy's own quasi-harmonic code; S = −dG/dT, V = dG/dP and B = −V dP/dV hold numerically.
- **Accuracy** follows the training functional: at 300 K the volume expansion is 79 × 10⁻⁶/K for Al and 41 × 10⁻⁶/K for MgO, above the measured values (about 69 and 31).
- **Imaginary phonons** at the relaxed volume are refused: such a phase has no harmonic free energy. Volumes where they appear are left out and counted.
- **Limits:** phonons change with volume only, so strongly anharmonic crystals and temperatures near melting are out of reach. There is no electronic free energy.

</details>
