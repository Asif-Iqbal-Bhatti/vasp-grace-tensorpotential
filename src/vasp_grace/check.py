#!/usr/bin/env python3
"""
check.py

Physics checks of a potential on your own structure, before a long run.

A simulation can finish, look plausible and still be wrong. These checks need no
reference data: every correct potential must pass them, whatever its accuracy.

    translation     energy and forces do not change when the crystal is shifted
    rotation        energy is unchanged and forces turn with the crystal
    permutation     reordering the atoms reorders the forces and nothing else
    net force       forces sum to zero
    forces          forces are minus the gradient of the energy
    stress          stress is the strain derivative of the energy
    closed loop     no net work around a closed path
    extensivity     energy per atom does not depend on the supercell
    NVE             total energy neither drifts nor fluctuates too much in MD with your
                    time step and temperature

A pass does not mean the potential is accurate for your material: compare with DFT,
or use the CALM uncertainty of grace-active-learning, for that. The checks come
from Physics Tripwires, https://github.com/Asif-Iqbal-Bhatti/Catalyst_Fund_Physics_Tripwires

Usage
-----
    grace-check --poscar POSCAR
    grace-check --poscar POSCAR --model my_model/ --timestep 2 --temperature 800

Writes check_report.txt. The exit code is 1 if a check fails, so a job script can
stop there.
"""

import os
import sys
import argparse
import numpy as np
from ase import units
from ase.build import make_supercell
from ase.io import read
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ase.md.verlet import VelocityVerlet

try:
    from .calculator import load_calculator, DEFAULT_MODEL
except ImportError:  # run as a plain script: python check.py
    from calculator import load_calculator, DEFAULT_MODEL

# Limits, wide enough for the rounding noise of single-precision models
TOLERANCES = {
    "energy": 1e-5,        # eV/atom
    "force": 5e-3,         # eV/Å
    "gradient": 2e-2,      # eV/Å
    "stress": 0.3,         # GPa
    "loop": 1e-3,          # eV
    "drift": 1.0,          # meV/atom/ps
    "fluctuation": 0.05,   # total over kinetic energy
}


def _evaluate(atoms, calc):
    a = atoms.copy()
    a.calc = calc
    return a.get_potential_energy(), a.get_forces().copy()


def _derivative(f, h):
    """df/dx at 0, fourth order: leaves room for a large step, which beats rounding noise."""
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


def static_checks(atoms, calc, seed=0, n_forces=6):
    """List of (name, deviation, limit, unit) for a slightly rattled copy of `atoms`."""
    rng = np.random.default_rng(seed)
    T = TOLERANCES
    a = atoms.copy()
    a.set_constraint()
    a.positions += rng.normal(0, 0.04, a.positions.shape)
    n = len(a)
    e0, f0 = _evaluate(a, calc)
    out = []

    def compare(name, e, f):
        out.append((f"{name}, energy", abs(e - e0) / n, T["energy"], "eV/atom"))
        out.append((f"{name}, forces", np.abs(f - f0).max(), T["force"], "eV/Å"))

    b = a.copy()
    b.positions += [0.37, -1.21, 2.05]
    compare("translation", *_evaluate(b, calc))

    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    R = q * np.sign(np.diag(r))
    R *= np.linalg.det(R)                       # a proper rotation
    b = a.copy()
    b.set_cell(a.cell.array @ R, scale_atoms=False)
    b.positions = a.positions @ R
    e, f = _evaluate(b, calc)
    compare("rotation", e, f @ R.T)

    order = rng.permutation(n)
    e, f = _evaluate(a[order], calc)
    back = np.empty_like(f)
    back[order] = f
    compare("permutation", e, back)

    out.append(("net force, per atom", np.abs(f0.sum(axis=0)).max() / n, T["force"], "eV/Å"))

    worst = 0.0
    for atom, x in zip(rng.integers(n, size=n_forces), rng.integers(3, size=n_forces)):
        def energy(h):
            c = a.copy()
            c.positions[atom, x] += h
            return _evaluate(c, calc)[0]
        worst = max(worst, abs(-_derivative(energy, 0.03) - f0[atom, x]))
    out.append(("forces = -dE/dr", worst, T["gradient"], "eV/Å"))

    try:
        c = a.copy()
        c.calc = calc
        stress = c.get_stress(voigt=False)
    except Exception:                           # a potential without stress
        stress = None
    if stress is not None:
        worst = 0.0
        for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
            def energy(h):
                strain = np.eye(3)
                strain[i, j] += h / 2
                strain[j, i] += h / 2
                c = a.copy()
                c.set_cell(a.cell.array @ strain, scale_atoms=True)
                return _evaluate(c, calc)[0]
            worst = max(worst, abs(_derivative(energy, 0.004) / a.get_volume() - stress[i, j]))
        out.append(("stress = dE/dε / V", worst / units.GPa, T["stress"], "GPa"))

    # work around a circle of radius 0.15 Å; the midpoint rule converges fast on it
    atom, turns, work = int(rng.integers(n)), 40, 0.0
    phi = 2 * np.pi * np.arange(turns) / turns
    for p in phi:
        c = a.copy()
        c.positions[atom] += 0.15 * np.array([np.cos(p), np.sin(p), 0])
        tangent = 0.15 * np.array([-np.sin(p), np.cos(p), 0]) * 2 * np.pi / turns
        work += _evaluate(c, calc)[1][atom] @ tangent
    out.append(("work around a closed loop", abs(work), T["loop"], "eV"))

    axis = int(np.argmin(a.cell.lengths()))
    P = np.eye(3, dtype=int)
    P[axis, axis] = 2
    e, _ = _evaluate(make_supercell(a, P), calc)
    out.append(("extensivity, doubled cell", abs(e / (2 * n) - e0 / n), T["energy"], "eV/atom"))
    return [(name, float(v), lim, unit) for name, v, lim, unit in out]


def nve_checks(atoms, calc, timestep=2.0, temperature=300.0, steps=500, seed=0):
    """
    Two properties of the total energy in NVE MD: its drift (meV/atom/ps), and its
    fluctuation relative to that of the kinetic energy. The fluctuation comes from the
    time step alone and grows as its square: too large a step shows there long before
    the energy drifts or the run blows up.
    """
    a = atoms.copy()
    a.set_constraint()
    a.calc = calc
    # twice the temperature: half of it goes into potential energy
    thermalize_momenta(a, 2 * temperature, rng=np.random.default_rng(seed))
    Stationary(a)
    md = VelocityVerlet(a, timestep=timestep * units.fs)
    total, kinetic = [], []
    drift = ratio = float("inf")
    for _ in range(max(50, steps)):
        md.run(1)
        kinetic.append(a.get_kinetic_energy() / len(a))
        total.append(kinetic[-1] + a.get_potential_energy() / len(a))
        if not np.isfinite(total[-1]) or a.get_temperature() > 50 * temperature + 1e4:
            break
    else:
        skip = len(total) // 5
        t = np.arange(len(total))[skip:] * timestep * 1e-3
        line = np.polyfit(t, total[skip:], 1)
        drift = abs(line[0]) * 1e3
        ratio = np.std(total[skip:] - np.polyval(line, t)) / np.std(kinetic[skip:])
    return [("NVE energy drift", float(drift), TOLERANCES["drift"], "meV/atom/ps"),
            ("NVE fluctuation, E_tot / E_kin", float(ratio), TOLERANCES["fluctuation"], "(time step)")]


def main():
    p = argparse.ArgumentParser(description="Physics checks of a GRACE model on your structure.")
    p.add_argument("--poscar", default="POSCAR", help="Structure (default: POSCAR).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--timestep", type=float, default=2.0, help="MD time step to test, in fs (default: 2).")
    p.add_argument("--temperature", type=float, default=300.0, help="MD temperature to test (default: 300 K).")
    p.add_argument("--nve_steps", type=int, default=500, help="Length of the NVE test; 0 skips it (default: 500).")
    p.add_argument("--min_atoms", type=int, default=32,
                   help="Repeat a smaller cell up to at least this many atoms (default: 32).")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed of the random displacements and velocities (default: 0).")
    args = p.parse_args()
    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)

    atoms = read(args.poscar, format="vasp")
    while len(atoms) < args.min_atoms:
        reps = [1, 1, 1]
        reps[int(np.argmin(atoms.cell.lengths()))] = 2
        atoms = atoms.repeat(reps)
    calc = load_calculator(args.model)
    print(f"{atoms.get_chemical_formula()}, {len(atoms)} atoms")
    results = static_checks(atoms, calc, args.seed)
    if args.nve_steps:
        results += nve_checks(atoms, calc, args.timestep, args.temperature, args.nve_steps, args.seed)

    lines = [f"grace-check: {args.model} on {atoms.get_chemical_formula()} ({args.poscar})",
             f"NVE test: {args.timestep:g} fs, {args.temperature:g} K", "",
             f"{'':6}{'check':32}{'deviation':>12}{'limit':>10}"]
    failed = 0
    for name, value, limit, unit in results:
        ok = value <= limit                     # NaN fails
        failed += not ok
        lines.append(f"{'ok' if ok else 'FAIL':6}{name:32}{value:12.2e}{limit:10.0e}  {unit}")
    lines += ["", "All checks passed. This tests consistency, not accuracy for your material." if not failed
              else f"{failed} check(s) failed: do not trust a simulation with this setup."]
    text = "\n".join(lines)
    print("\n" + text)
    with open("check_report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
