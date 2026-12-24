[← All guides](README.md) · [Main page](../../README.md)

# Correct the model with measurements

Universal potentials are trained on DFT and inherit its errors: in our checks on oxides, a carbonate and ZnS, GRACE models make crystals 2 to 4 % too light and their vibrations about 6 % too slow. `grace-calibrate` corrects this with a few numbers from a measurement or a handbook. No DFT is needed.

## 1. Write down what is measured

`data.txt`, one block per crystal. The structure file holds the **measured** lattice constants and atomic positions, the lines are in cm⁻¹:

```
rutile.vasp
    raman     143 447 612 826
    infrared  172 189 388 500
calcite.vasp
    raman     156 282 712 1086 1435
zincblende.vasp
    raman     271
```

For polar vibrations give the transverse frequency. You can leave out lines that were not seen.

## 2. Correct the model

```bash
grace-calibrate --measured data.txt
```

## 3. Use it in every tool

```bash
grace-light --poscar POSCAR --model GRACE-3L-OMAT-large+calibration.json
```

In an `INCAR`: `GRACE_MODEL = GRACE-3L-OMAT-large+calibration.json`

## Does it help for crystals it has not seen?

The three crystals above were used for the correction. These were not:

| Crystal | | GRACE | Corrected |
|---|---|---|---|
| Wurtzite ZnS | 4 Raman lines, error | 5.0 % | **1.8 %** |
| | density | −2.3 % | **−0.2 %** |
| Anatase TiO₂ | 6 Raman lines, error | 11.6 % | **5.9 %** |
| | density | −3.2 % | **−1.2 %** |
| Aragonite CaCO₃ | density | −3.6 % | **+0.3 %** |

![Errors of the lines before and after the correction, for the fitted crystals and for new ones](../assets/calibrate.png)

Errors of lines are root mean squares. A first version overshot on anatase, which is why the smoothness of the correction is now chosen from the data; wurtzite and aragonite played no part in the development.

Two things to know:

- **Check the column "left out".** Each line is predicted once without using it. If this is worse than plain GRACE, the tool tells you not to use the correction. This happens with too few lines or a wrong assignment.
- **It works for the elements in your data.** Other elements get only a general factor. Correct TiO₂ with TiO₂, not with ZnS.

`--test other.txt` compares with measured crystals that are kept out of the fit. `--predict new.vasp` gives the lines of a new crystal with error bars.

## How it works

The corrected energy is (1 + *a*) times GRACE plus a small, smooth function of the distance for each pair of elements. At the measured structure the forces and the stress must vanish and the vibrations must have the measured frequencies. All of this is linear in the correction, so each crystal costs one small phonon calculation. Among all corrections that fit, the tool takes the smallest and smoothest, with a Bayesian estimate.

## Limits

- Measurements at room temperature go into the potential. A simulation at finite temperature adds thermal expansion a second time.
- Do not compare energies of different compositions with a corrected model.
- Low-frequency vibrations are corrected less well. For lines left out of the fit the error is 3.5 % above 200 cm⁻¹ and 9.3 % over all lines (plain GRACE at the same structures: 4.0 % and 15.4 %).

## Files

`calibration.json` (the correction), `calibrate_summary.txt`, `calibrate.dat`, `calibrate.png`.
