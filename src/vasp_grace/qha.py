#!/usr/bin/env python3
"""
qha.py

Thermal properties of a crystal from phonons at several volumes (quasi-harmonic
approximation): thermal expansion, heat capacity, bulk modulus and Gibbs energy as
functions of temperature.

Method
------
    1. Relax the primitive cell at --pressure. For each volume around it, relax the cell shape and the atoms
       at that volume.
    2. Phonons at each volume (phonopy, space-group symmetrized), and from them the
       vibrational free energy F(V, T) on a q-mesh, with zero-point motion.
    3. At each temperature, fit E(V) + F(V, T) with a Birch-Murnaghan curve. The minimum
       gives V(T), the Gibbs energy at --pressure and the bulk modulus B(T).
    4. α = dlnV/dT = (dS/dV) / B,  Cp = Cv + T V α² B,  Grüneisen parameter γ = V α B / Cv.

Usage
-----
    grace-qha --poscar POSCAR --supercell 3 3 3
    grace-qha --poscar POSCAR --supercell 3 3 3 --tmax 800 --pressure 5
    grace-qha --poscar POSCAR_a --compare POSCAR_b        # which phase wins at T?

Outputs
-------
    qha.dat           T, V, lengths, α, B, Cv, Cp, S, γ, G
    qha_volumes.dat   E, lowest frequency and F(0 K) at each volume
    qha_compare.dat   G(compare) - G(poscar) at each temperature, with --compare
    qha.png, qha_summary.txt

Limits: phonons depend on temperature only through the volume. This fails for strongly
anharmonic crystals and close to melting. Crystals with imaginary phonons at 0 K are
refused. No electronic free energy (matters for metals only at high temperature).
"""

import os
import sys
import argparse
import numpy as np
from ase import units
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS
from scipy.optimize import brentq

try:
    from .calculator import load_calculator, DEFAULT_MODEL
    from .condmat.phonon_tools import have_phonopy, phonopy_phonons
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator, DEFAULT_MODEL
    from vasp_grace.condmat.phonon_tools import have_phonopy, phonopy_phonons

THZ = units._hplanck * 1e12 / units._e          # THz -> eV
KB = units.kB
IMAGINARY = -0.1                                # THz; smaller values are noise near Γ


def relax(atoms, calc, volume=None, pressure=0.0, fmax=1e-3, steps=300):
    """Relax cell and atoms with the space group kept, at a fixed volume if one is given,
    otherwise at `pressure` (eV/Å³)."""
    a = atoms.copy()
    if volume:
        a.set_cell(a.cell.array * (volume / a.get_volume())**(1 / 3), scale_atoms=True)
    a.calc = calc
    a.set_constraint(FixSymmetry(a, symprec=1e-3))
    ok = bool(BFGS(FrechetCellFilter(a, constant_volume=bool(volume),
                                    scalar_pressure=0.0 if volume else pressure), logfile=None).run(fmax=fmax, steps=steps))
    a.set_constraint()
    return a, ok


class Vibrations:
    """Harmonic thermodynamics of one structure from its frequencies on a q-mesh."""

    def __init__(self, atoms, calc, supercell, mesh, delta=0.01):
        ph = phonopy_phonons(atoms, calc, tuple(supercell), delta, save=None, space_group=False).phonon
        ph.run_mesh(mesh, is_gamma_center=True, is_mesh_symmetry=True)
        d = ph.get_mesh_dict()
        self.min_thz = float(d["frequencies"].min())
        w = np.repeat(d["weights"][:, None], d["frequencies"].shape[1], axis=1) / d["weights"].sum()
        keep = d["frequencies"] > 1e-2                    # not the translations at Γ
        self.e, self.w = d["frequencies"][keep] * THZ, w[keep]

    def free_energy(self, T):
        f = 0.5 * self.e
        if T > 0:
            f = f + KB * T * np.log1p(-np.exp(-self.e / (KB * T)))
        return float(self.w @ f)

    def entropy(self, T):
        if T <= 0:
            return 0.0
        x = self.e / (KB * T)
        return float(self.w @ (KB * (x / np.expm1(x) - np.log1p(-np.exp(-x)))))

    def cv(self, T):
        if T <= 0:
            return 0.0
        x = np.minimum(self.e / (KB * T), 500)
        return float(self.w @ (KB * x**2 * np.exp(-x) / (-np.expm1(-x))**2))


def interpolate(volumes, values, V):
    """Smooth function of volume through a few points (parabola in ln V)."""
    return float(np.polyval(np.polyfit(np.log(volumes), values, min(2, len(volumes) - 1)), np.log(V)))


def equilibrium(volumes, F, pressure=0.0):
    """
    (V, G, B) where the pressure of the fitted curve F(V) equals `pressure`, or None if
    that is outside the computed volumes. Third-order Birch-Murnaghan: a cubic polynomial
    in V^(-2/3), fitted by linear least squares. An iterative fit stops slightly early,
    and that noise is visible in the thermal expansion.
    """
    v0 = volumes.mean()
    p = np.poly1d(np.polyfit((volumes / v0)**(-2 / 3), F, 3))
    d1, d2 = p.deriv(), p.deriv(2)

    def slope(V):                                       # dF/dV + P
        x = (V / v0)**(-2 / 3)
        return -2 / 3 * x / V * d1(x) + pressure

    if not slope(volumes.min()) < 0 < slope(volumes.max()):
        return None
    V = brentq(slope, volumes.min(), volumes.max(), xtol=1e-12)
    x = (V / v0)**(-2 / 3)
    curvature = (4 / 9 * x**2 * d2(x) + 10 / 9 * x * d1(x)) / V**2
    return V, float(p(x)) + pressure * V, V * curvature


def quasi_harmonic(volumes, energies, vibrations, temperatures, pressure=0.0):
    """
    Thermodynamics per cell at each temperature. pressure in eV/Å³. Returns a dict of
    arrays T, V, B (GPa), G, Cv, Cp, S (eV/K), alpha (1/K), gamma. Temperatures at which
    the equilibrium volume leaves the computed range are dropped.
    """
    volumes, energies = np.asarray(volumes), np.asarray(energies)
    v0 = volumes.mean()
    x = (volumes / v0)**(-2 / 3)
    rows = []
    for T in temperatures:
        found = equilibrium(volumes, energies + [v.free_energy(T) for v in vibrations], pressure)
        if found is None:
            break
        V, G, B = found
        # α = (dS/dV)_T / B, a Maxwell relation: no differences between temperatures
        s = np.poly1d(np.polyfit(x, [v.entropy(T) for v in vibrations], 3))
        y = (V / v0)**(-2 / 3)
        alpha = float(-2 / 3 * y / V * s.deriv()(y)) / B if T > 0 else 0.0
        cv = interpolate(volumes, [v.cv(T) for v in vibrations], V)
        rows.append((T, V, B / units.GPa, G, cv, cv + T * V * alpha**2 * B, float(s(y)), alpha,
                     V * alpha * B / cv if cv > 1e-7 else np.nan))
    keys = ("T", "V", "B", "G", "Cv", "Cp", "S", "alpha", "gamma")
    return {k: np.array([r[i] for r in rows]) for i, k in enumerate(keys)}


def run(atoms, calc, supercell, mesh, strains, temperatures, pressure=0.0, delta=0.01):
    """Whole calculation for one phase. Returns (result dict, volume table, relaxed atoms)."""
    # the volumes are centred on the one at this pressure
    base, ok = relax(atoms, calc, pressure=pressure * units.GPa)
    table, vib = [], []
    for x in strains:
        a, good = relax(base, calc, base.get_volume() * (1 + x))
        ok &= good
        v = Vibrations(a, calc, supercell, mesh, delta)
        table.append((a.get_volume(), a.get_potential_energy(), v.min_thz, v.free_energy(0), *a.cell.lengths()))
        vib.append(v)
        print(f"  V = {a.get_volume():9.3f} Å³   E = {table[-1][1]:12.5f} eV   lowest frequency {v.min_thz:6.2f} THz")
    table = np.array(table)
    usable = table[:, 2] > IMAGINARY
    static = int(np.argmin(np.abs(np.asarray(strains))))
    if not usable[static]:
        raise ValueError(f"imaginary phonons ({table[static, 2]:.2f} THz) at the relaxed volume: this structure is not "
                         "a minimum, so it has no harmonic free energy. Try a larger supercell or another phase")
    if usable.sum() < 5:
        raise ValueError("fewer than 5 volumes without imaginary phonons; use a smaller --strain_max")
    res = quasi_harmonic(table[usable, 0], table[usable, 1], [v for v, u in zip(vib, usable) if u],
                         temperatures, pressure * units.GPa)
    if not len(res["T"]):
        raise ValueError("no equilibrium volume in the computed range; change --strain_min / --strain_max")
    lengths = [[interpolate(table[usable, 0], table[usable, 4 + i], V) for i in range(3)] for V in res["V"]]
    res["lengths"] = np.array(lengths)
    res.update(natoms=len(atoms), converged=ok, dropped=int((~usable).sum()))
    return res, table, base


def write_table(res, filename="qha.dat"):
    n, J = res["natoms"], units._e * units._Nav
    head = "T_K  V_A3/atom  a_A  b_A  c_A  alpha_1e-6/K  B_GPa  Cv_J/mol/K  Cp_J/mol/K  S_J/mol/K  gamma  G_eV/atom   (mol of atoms)"
    np.savetxt(filename, np.column_stack([
        res["T"], res["V"] / n, res["lengths"], res["alpha"] * 1e6, res["B"], res["Cv"] * J / n, res["Cp"] * J / n,
        res["S"] * J / n, res["gamma"], res["G"] / n]),
        fmt="%8.1f %10.4f %9.5f %9.5f %9.5f %9.3f %9.3f %9.3f %9.3f %9.3f %7.3f %12.6f", header=head)


def crossings(T, difference):
    """Temperatures where the difference changes sign."""
    i = np.flatnonzero(difference[:-1] * difference[1:] < 0)
    return [float(T[k] - difference[k] * (T[k + 1] - T[k]) / (difference[k + 1] - difference[k])) for k in i]


def plot(res, title, other=None):
    import matplotlib.pyplot as plt
    n, J = res["natoms"], units._e * units._Nav
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
    ax[0].plot(res["T"], res["alpha"] * 1e6)
    ax[0].set(ylabel="Volume expansion α (10⁻⁶/K)")
    ax[1].plot(res["T"], res["Cp"] * J / n, label="Cp")
    ax[1].plot(res["T"], res["Cv"] * J / n, "--", label="Cv")
    ax[1].axhline(3 * units._k * units._Nav, color="0.7", lw=0.8)
    ax[1].set(ylabel="Heat capacity (J/mol/K, per mol of atoms)")
    ax[1].legend()
    if other is None:
        ax[2].plot(res["T"], res["B"])
        ax[2].set(ylabel="Isothermal bulk modulus (GPa)")
    else:
        ax[2].plot(*other)
        ax[2].axhline(0, color="0.7", lw=0.8)
        ax[2].set(ylabel="G(compare) − G(poscar) (meV/atom)")
    for x in ax:
        x.set_xlabel("Temperature (K)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig("qha.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Thermal expansion, heat capacity and free energy (quasi-harmonic).")
    p.add_argument("--poscar", default="POSCAR", help="Primitive cell (default: POSCAR).")
    p.add_argument("--compare", metavar="POSCAR", help="Second phase: free-energy difference and transition temperature.")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--supercell", type=int, nargs=3, default=[3, 3, 3], help="Phonon supercell (default: 3 3 3).")
    p.add_argument("--supercell2", type=int, nargs=3, help="Phonon supercell of --compare (default: --supercell).")
    p.add_argument("--mesh", type=float, default=40, help="q-mesh density: length in Å (default: 40).")
    p.add_argument("--tmax", type=float, default=1000, help="Highest temperature in K (default: 1000).")
    p.add_argument("--tstep", type=float, default=10, help="Temperature step in K (default: 10).")
    p.add_argument("--pressure", type=float, default=0.0, help="Pressure in GPa (default: 0).")
    p.add_argument("--volumes", type=int, default=9, help="Number of volumes (default: 9).")
    p.add_argument("--strain_min", type=float, default=-0.04, help="Smallest volume change (default: -0.04).")
    p.add_argument("--strain_max", type=float, default=0.08, help="Largest volume change (default: 0.08).")
    args = p.parse_args()
    if not have_phonopy():
        print('Error: grace-qha needs phonopy: pip install "vasp-grace[condmat]"'); sys.exit(1)
    for f in filter(None, (args.poscar, args.compare)):
        if not os.path.exists(f):
            print(f"Error: {f} not found."); sys.exit(1)
    if args.volumes < 5 or not args.strain_min < 0 < args.strain_max:
        p.error("need at least 5 volumes, and --strain_min < 0 < --strain_max")

    if args.compare:
        one, two = (read(f, format="vasp").symbols.formula.reduce()[0].count() for f in (args.poscar, args.compare))
        if one != two:
            print("Error: --compare needs a phase of the same composition"); sys.exit(1)

    calc = load_calculator(args.model)
    T = np.arange(0, args.tmax + args.tstep / 2, args.tstep)
    strains = np.linspace(args.strain_min, args.strain_max, args.volumes)
    results = []
    for f, sc in ((args.poscar, args.supercell), (args.compare, args.supercell2 or args.supercell)):
        if f:
            atoms = read(f, format="vasp")
            print(f"{f}: {atoms.get_chemical_formula()}")
            try:
                results.append((atoms, *run(atoms, calc, sc, args.mesh, strains, T, args.pressure)))
            except ValueError as err:
                print(f"Error: {f}: {err}"); sys.exit(1)
    atoms, res, table, base = results[0]
    n, J = res["natoms"], units._e * units._Nav
    write_table(res)
    np.savetxt("qha_volumes.dat", table, fmt="%12.6f", header="V_A3  E_eV  min_freq_THz  F_0K_eV  a_A  b_A  c_A")

    lines = [f"{atoms.get_chemical_formula()}, model {args.model}, {args.pressure:g} GPa",
             f"Static volume at this pressure (no vibrations): {base.get_volume() / n:.4f} Å³/atom", "",
             "    T      V (Å³/atom)  α (10⁻⁶/K)   B (GPa)   Cp (J/mol/K)   γ"]
    for t in (0, 100, 300, 500, 1000, 1500, 2000):
        i = int(np.argmin(np.abs(res["T"] - t)))
        if abs(res["T"][i] - t) < 1e-6:
            lines.append(f"{t:6g} {res['V'][i] / n:12.4f} {res['alpha'][i] * 1e6:12.2f} {res['B'][i]:10.1f} "
                         f"{res['Cp'][i] * J / n:11.2f} {res['gamma'][i]:9.2f}")
    lines.append("")
    for r, name in ((x[1], f) for x, f in zip(results, (args.poscar, args.compare))):
        if not r["converged"]:
            lines.append(f"WARNING: {name}: a relaxation did not converge")
        if r["dropped"]:
            lines.append(f"WARNING: {name}: {r['dropped']} volume(s) with imaginary phonons left out")
        if r["T"][-1] < T[-1]:
            lines.append(f"WARNING: {name}: stopped at {r['T'][-1]:g} K, where the crystal expands beyond the computed "
                         "volumes; raise --strain_max if you trust phonons there")
    other = None
    if args.compare:
        r2 = results[1][1]
        k = min(len(res["T"]), len(r2["T"]))
        diff = r2["G"][:k] / r2["natoms"] - res["G"][:k] / n
        other = (res["T"][:k], 1e3 * diff)
        np.savetxt("qha_compare.dat", np.column_stack(other), fmt="%10.4f", header="T_K  G(compare)-G(poscar)_meV/atom")
        at = crossings(res["T"][:k], diff)
        lines.append(f"G({args.compare}) - G({args.poscar}): {1e3 * diff[0]:+.2f} meV/atom at 0 K, "
                     f"{1e3 * diff[-1]:+.2f} at {res['T'][k - 1]:g} K")
        lines.append("Transition temperature: " + (", ".join(f"{t:.0f} K" for t in at) if at else "none in this range"))
        for x in at:
            slope = abs(np.interp(x, res["T"][:k], np.gradient(diff, res["T"][:k])))
            lines.append(f"  An error of 5 meV/atom in the energy difference moves {x:.0f} K by {5e-3 / slope:.0f} K")
    text = "\n".join(lines)
    with open("qha_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    plot(res, f"{atoms.get_chemical_formula()} ({args.model})", other)
    print("\n" + text + "\nWritten: qha.dat, qha_volumes.dat, qha_summary.txt, qha.png"
          + (", qha_compare.dat" if args.compare else ""))


if __name__ == "__main__":
    main()
