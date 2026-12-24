[← All guides](README.md) · [Main page](../../README.md)

# Dislocations

Edge, screw and mixed dislocations.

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
