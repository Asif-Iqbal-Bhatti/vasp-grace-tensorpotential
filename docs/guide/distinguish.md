[← All guides](README.md) · [Main page](../../README.md)

# Which structure do I have?

You have a sample and two or more structures that it could be. `grace-distinguish` tells you which measurement separates them and where to look.

```bash
grace-distinguish --poscars rutile.vasp anatase.vasp brookite.vasp
```

It relaxes each candidate, predicts what common experiments would show, and ranks them. For the three forms of TiO₂:

```
anatase or brookite?
  clear    10.0  powder diffraction: peak at 2θ = 30.5° (intensity 100) in brookite, none near in anatase
```

That is the peak used in practice to find brookite (measured at 30.8°).

![Predicted diffraction patterns and Raman lines of rutile, anatase and brookite, with markers at the peaks that separate them](../assets/distinguish_tio2.png)

## How to read it

| Word | Separation | Meaning |
|---|---|---|
| clear | above 2 | The difference is more than twice the expected error |
| risky | 1 to 2 | It may work |
| no use | below 1 | Do not rely on it |
| yes/no | – | Exact, from symmetry: one structure allows the effect and the other forbids it |

The last line names the fewest measurements that separate all candidates.

- **Seeing a marker rules out the other structure.** Not seeing it proves little, because an allowed Raman line can be too weak to see.
- **Mirror images** (left and right quartz) give the same result in all these tests, and the tool says so.

## How accurate is it?

Compared with experiment, `GRACE-2L-OAM` gives:

| Quantity | Checked on | Error |
|---|---|---|
| Raman frequencies | 16 lines of rutile, anatase, zinc blende and calcite | 9 % (root mean square), nearly always too low |
| Density | The same and aragonite | 2 to 3 % too low |
| Diffraction intensities | Rutile, anatase, quartz and silicon, against pymatgen | Within 5 points of 100 |

These errors are the defaults behind the separation. Change them with `--length_error`, `--frequency_error` and `--modulus_error`.

**Known weak point:** soft vibrations. For rutile the model finds an unstable vibration that the real crystal does not have. The tool warns about it and gives soft lines a larger error.

**Not included:** Raman and infrared intensities, the splitting of polar vibrations into transverse and longitudinal ones, thermal motion, texture and mixtures.

## Files

`distinguish_summary.txt` (the ranking), `distinguish.dat` (all peaks and lines), `distinguish.png` (the figure).
