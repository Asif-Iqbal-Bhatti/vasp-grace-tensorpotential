#!/usr/bin/env python3
"""
neb.py

Migration barriers with the climbing-image nudged elastic band (CI-NEB) method on
a GRACE potential.

Reads two endpoints, or VASP's NEB folders (00/POSCAR, 01/POSCAR, ...). The cell
stays fixed. Steps:

    1. Relax both endpoints.
    2. Interpolate the images (IDPP, or linear), unless they come from folders.
    3. Converge the band, then let the highest image climb to the saddle point.
    4. Report forward and reverse barriers, and point out an endpoint or path that
       is not what a single hop should look like.
    5. Optional: --saddle checks that the saddle has exactly one imaginary mode and
       gives the attempt frequency (Vineyard) and hop rate. --committee recomputes
       the barrier with other models, --calm flags images outside the training data.

Usage
-----
    grace-neb --initial POSCAR_i --final POSCAR_f --images 5
    grace-neb --folders . --saddle --temperature 300
    grace-neb --initial POSCAR_i --final POSCAR_f --committee GRACE-2L-OMAT GRACE-1L-OAM

Outputs
-------
    neb.dat              image, path length, energy, largest force, γ
    neb.png              energy profile
    neb_summary.txt      barriers and checks
    neb_images/NN/POSCAR relaxed images, ready as a starting path for a VASP NEB

References
----------
Henkelman, Uberuaga, Jónsson, J. Chem. Phys. 113, 9901 (2000) (climbing image);
Henkelman, Jónsson, J. Chem. Phys. 113, 9978 (2000) (improved tangent);
Smidstrup et al., J. Chem. Phys. 140, 214106 (2014) (IDPP);
Vineyard, J. Phys. Chem. Solids 3, 121 (1957) (attempt frequency).
"""

import os
import re
import sys
import argparse
import numpy as np
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE, LBFGS

try:
    from .calculator import load_calculator, enable_calm, DEFAULT_MODEL
except ImportError:  # run as a plain script: python neb.py
    from calculator import load_calculator, enable_calm, DEFAULT_MODEL

# sqrt(eV / Å² / amu) -> THz
SQRT_TO_THZ = np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi) / 1e12


# ──────────────────────────────────────────────────────────────────────────────
# Path
# ──────────────────────────────────────────────────────────────────────────────

def read_folders(root):
    """Images from VASP NEB folders root/00, root/01, ..."""
    names = sorted((d for d in os.listdir(root) if re.fullmatch(r"\d\d", d)), key=int)
    if len(names) < 3 or [int(n) for n in names] != list(range(len(names))):
        raise ValueError(f"need consecutive folders 00, 01, 02, ... in {root}, found {names}")
    return [read(os.path.join(root, n, "POSCAR"), format="vasp") for n in names]


def displacement(a, b):
    """Minimum-image displacement (atoms, 3) from a to b."""
    return find_mic(b.positions - a.positions, a.cell, a.pbc)[0]


def continuous(images):
    """Copies of the images in which no atom jumps across the cell boundary."""
    out = [images[0].copy()]
    for a in images[1:]:
        b = a.copy()
        b.positions = out[-1].positions + displacement(out[-1], a)
        out.append(b)
    return out


def check_endpoints(first, last):
    if first.get_chemical_symbols() != last.get_chemical_symbols():
        raise ValueError("the endpoints need the same atoms in the same order")
    if np.abs(first.cell.array - last.cell.array).max() > 1e-3:
        raise ValueError("the endpoints need the same cell")


def freeze(atoms, calc):
    """Copy of atoms that keeps the energy and forces from calc."""
    a = atoms.copy()
    a.calc = calc
    e, f = a.get_potential_energy(), a.get_forces()
    a.calc = SinglePointCalculator(a, energy=e, forces=f)
    return a


def relax(atoms, calc, fmax, steps):
    a = atoms.copy()
    a.calc = calc
    ok = bool(LBFGS(a, logfile=None).run(fmax=fmax, steps=steps))
    return freeze(a, calc), ok


def interpolate(first, last, n_images, method="idpp"):
    images = [first] + [first.copy() for _ in range(n_images)] + [last]
    NEB(images).interpolate(method=method, mic=True)
    return images


def run_neb(images, calc, fmax=0.03, steps=500, spring=2.0, relax_ends=True, end_fmax=None, log=None):
    """
    Converge the band and then the climbing image. `images` includes both
    endpoints. Returns (images with stored energies, dict of convergence flags).
    """
    images = continuous(images)
    first, last = images[0], images[-1]
    flags = {"endpoints": True}
    if relax_ends:
        end_fmax = end_fmax or fmax / 3
        (first, ok1), (last, ok2) = (relax(a, calc, end_fmax, steps) for a in (first, last))
        flags["endpoints"] = ok1 and ok2
    else:
        first, last = freeze(first, calc), freeze(last, calc)
    band = [first]
    for a in images[1:-1]:
        b = a.copy()
        b.calc = calc
        band.append(b)
    band.append(last)
    options = dict(k=spring, method="improvedtangent", allow_shared_calculator=True)
    # a rough band first: climbing from a poor path can end at the wrong saddle
    FIRE(NEB(band, climb=False, **options), logfile=log).run(fmax=max(5 * fmax, 0.1), steps=steps)
    flags["band"] = bool(FIRE(NEB(band, climb=True, **options), logfile=log).run(fmax=fmax, steps=steps))
    return [first] + [freeze(a, calc) for a in band[1:-1]] + [last], flags


def profile(images):
    """Path length (Å) and energy relative to the first image (eV)."""
    steps = [np.linalg.norm(displacement(a, b)) for a, b in zip(images, images[1:])]
    e = np.array([a.get_potential_energy() for a in images])
    return np.concatenate([[0], np.cumsum(steps)]), e - e[0]


def barriers(energies):
    """Saddle index, forward and reverse barrier, reaction energy, intermediate minima."""
    e = np.asarray(energies)
    top = int(np.argmax(e))
    minima = [i for i in range(1, len(e) - 1)
              if min(e[:i].max(), e[i + 1:].max()) - e[i] > 0.01 and e[i] < e[i - 1] and e[i] <= e[i + 1]]
    return {"saddle": top, "forward": float(e[top] - e[0]), "reverse": float(e[top] - e[-1]),
            "reaction": float(e[-1] - e[0]), "minima": minima}


# ──────────────────────────────────────────────────────────────────────────────
# Saddle point: modes, attempt frequency
# ──────────────────────────────────────────────────────────────────────────────

def local_frequencies(atoms, calc, active, delta=0.01):
    """
    Frequencies (THz, negative = imaginary) with only the `active` atoms moving. If
    that is every atom, the three translations of the crystal are left out.
    """
    a = atoms.copy()
    a.set_constraint()              # constraints would zero forces that belong in H
    a.calc = calc
    n = len(active)
    H = np.zeros((3 * n, 3 * n))
    for i, atom in enumerate(active):
        for x in range(3):
            f = []
            for sign in (1, -1):
                a.positions[atom, x] += sign * delta
                f.append(a.get_forces()[active].ravel())
                a.positions[atom, x] -= sign * delta
            H[3 * i + x] = (f[1] - f[0]) / (2 * delta)
    m = np.repeat(a.get_masses()[active], 3)
    D = 0.5 * (H + H.T) / np.sqrt(np.outer(m, m))
    if n == len(a):
        shift = np.sqrt(m)[:, None] * np.tile(np.eye(3), (n, 1))
        shift /= np.linalg.norm(shift, axis=0)
        P = np.linalg.svd(np.eye(3 * n) - shift @ shift.T)[0][:, :3 * n - 3]    # all but translations
        D = P.T @ D @ P
    w2 = np.linalg.eigvalsh(D)
    return np.sign(w2) * np.sqrt(np.abs(w2)) * SQRT_TO_THZ


def analyse_saddle(images, top, calc, radius=4.0, imag_tol=0.1):
    """
    Modes at the saddle and at the first image, for the atoms within `radius` of the
    ion that moves most, except atoms fixed in the POSCAR. A true saddle has exactly one imaginary mode. The Vineyard
    attempt frequency is Π ν(initial) / Π' ν(saddle), without the imaginary mode.
    """
    mover = int(np.argmax(np.linalg.norm(displacement(images[0], images[-1]), axis=1)))
    saddle = images[top]
    d = saddle.get_distances(mover, range(len(saddle)), mic=True)
    fixed = {int(i) for c in saddle.constraints for i in c.get_indices()}
    active = np.array([i for i in np.flatnonzero(d < radius) if i not in fixed])
    nu_ts = local_frequencies(saddle, calc, active)
    nu_0 = local_frequencies(images[0], calc, active)
    n_imag = int((nu_ts < -imag_tol).sum())
    prefactor = None
    if n_imag == 1 and nu_0[0] > 0 and nu_ts[1] > 0:
        prefactor = float(np.exp(np.log(nu_0).sum() - np.log(nu_ts[1:]).sum()))
    return {"mover": mover, "n_active": len(active), "n_imaginary": n_imag,
            "lowest_THz": nu_ts[:3].tolist(), "attempt_THz": prefactor}


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def write_images(images, root="neb_images"):
    for i, a in enumerate(images):
        folder = os.path.join(root, f"{i:02d}")
        os.makedirs(folder, exist_ok=True)
        write(os.path.join(folder, "POSCAR"), a, format="vasp", direct=True)


def plot(s, e, images, title, model, others):
    import matplotlib.pyplot as plt
    from ase.utils.forcecurve import fit_images
    fig, ax = plt.subplots(figsize=(5.5, 4))
    try:
        fit = fit_images(images)
        ax.plot(fit.fit_path, fit.fit_energies, "-", color="C0")
    except Exception:          # the fitted curve is only a guide to the eye
        ax.plot(s, e, "-", color="C0")
    ax.plot(s, e, "o", color="C0", label=model)
    for i, (name, eo) in enumerate(others.items()):
        ax.plot(s, eo, "x--", color=f"C{i + 1}", lw=0.8, label=name)
    ax.set(xlabel="Path length (Å)", ylabel="Energy (eV)", title=title)
    if others:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("neb.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Migration barrier by climbing-image NEB on a GRACE potential.")
    p.add_argument("--initial", help="POSCAR of the initial state.")
    p.add_argument("--final", help="POSCAR of the final state (same atom order and cell).")
    p.add_argument("--folders", metavar="DIR", help="Read the path from VASP NEB folders DIR/00, DIR/01, ...")
    p.add_argument("--images", type=int, default=5, help="Images between the endpoints (default: 5).")
    p.add_argument("--interpolation", choices=("idpp", "linear"), default="idpp",
                   help="First guess of the path between the endpoints (default: idpp).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--fmax", type=float, default=0.03, help="Force criterion in eV/Å (default: 0.03).")
    p.add_argument("--steps", type=int, default=500, help="Most steps per stage (default: 500).")
    p.add_argument("--spring", type=float, default=2.0, help="Spring constant in eV/Å² (default: 2).")
    p.add_argument("--no_relax_ends", action="store_true", help="Use the endpoints as given.")
    p.add_argument("--saddle", action="store_true",
                   help="Check for one imaginary mode at the saddle; attempt frequency and hop rate.")
    p.add_argument("--radius", type=float, default=4.0,
                   help="--saddle: atoms within this distance of the moving ion vibrate, unless fixed in the POSCAR "
                        "(default: 4 Å).")
    p.add_argument("--temperature", type=float, default=300.0, help="--saddle: T of the hop rate (default: 300 K).")
    p.add_argument("--calm", action="store_true", help="Extrapolation grade γ of each image (model with CALM).")
    p.add_argument("--committee", nargs="+", default=[], metavar="MODEL",
                   help="Barrier of the same path with these models, as an uncertainty estimate.")
    args = p.parse_args()

    try:
        if args.folders:
            images = read_folders(args.folders)
        elif args.initial and args.final:
            images = [read(f, format="vasp") for f in (args.initial, args.final)]
        else:
            p.error("give --initial and --final, or --folders")
        check_endpoints(images[0], images[-1])
    except (OSError, ValueError) as err:
        print(f"Error: {err}"); sys.exit(1)

    calc = load_calculator(args.model)
    relax_ends = not args.no_relax_ends
    if not args.folders:
        # relax first, so that the interpolation starts from the true minima
        ends = [relax(a, calc, args.fmax / 3, args.steps) if relax_ends else (freeze(a, calc), True)
                for a in images]
        images = interpolate(ends[0][0], ends[1][0], args.images, args.interpolation)
        ends_ok = ends[0][1] and ends[1][1]
        relax_ends = False
    moved = np.linalg.norm(displacement(images[0], images[-1]), axis=1)
    print("Atoms that move more than 0.5 Å: " +
          (", ".join(f"{images[0].symbols[i]}{i + 1} ({moved[i]:.2f} Å)" for i in np.flatnonzero(moved > 0.5)) or "none"))
    if moved.max() < 0.1:
        print("Error: the endpoints are the same structure (after relaxation)."); sys.exit(1)

    print(f"NEB with {len(images) - 2} images...")
    images, flags = run_neb(images, calc, args.fmax, args.steps, args.spring, relax_ends)
    if not args.folders:
        flags["endpoints"] = ends_ok
    s, e = profile(images)
    b = barriers(e)

    gamma = [None] * len(images)
    if args.calm:
        try:
            enable_calm(calc, args.model)
            for i, a in enumerate(images):
                c = a.copy()
                c.calc = calc
                c.get_potential_energy()
                gamma[i] = float(np.max(calc.results["gamma"]))
            calc.disable_uq()
        except ValueError as err:
            print(f"Warning: {err}")

    lines = [f"Model            : {args.model}",
             f"Forward barrier  : {b['forward']:.4f} eV",
             f"Reverse barrier  : {b['reverse']:.4f} eV",
             f"Reaction energy  : {b['reaction']:+.4f} eV",
             f"Saddle           : image {b['saddle']:02d} of 00-{len(images) - 1:02d}"]
    if not all(flags.values()):
        lines.append("WARNING: not converged (" + ", ".join(k for k, ok in flags.items() if not ok) + "); raise --steps")
    if b["saddle"] in (0, len(images) - 1):
        lines.append("WARNING: the energy is highest at an endpoint: no barrier along this path")
    if b["minima"]:
        lines.append("WARNING: intermediate minimum at image " + ", ".join(f"{i:02d}" for i in b["minima"]) +
                     ": more than one hop; run a separate NEB for each part")
    if args.saddle and 0 < b["saddle"] < len(images) - 1:
        print("Vibrations at the saddle and the initial state...")
        v = analyse_saddle(images, b["saddle"], calc, args.radius)
        lines.append(f"Imaginary modes  : {v['n_imaginary']} at the saddle ({v['n_active']} atoms free; lowest "
                     + ", ".join(f"{x:.2f}" for x in v["lowest_THz"]) + " THz)")
        if v["n_imaginary"] != 1:
            lines.append("WARNING: a hop saddle has exactly one imaginary mode")
        if v["attempt_THz"]:
            rate = v["attempt_THz"] * 1e12 * np.exp(-b["forward"] / (units.kB * args.temperature))
            lines += [f"Attempt frequency: {v['attempt_THz']:.2f} THz (Vineyard, harmonic)",
                      f"Hop rate         : {rate:.3e} 1/s at {args.temperature:g} K (this hop only)"]
    others = {}
    for name in args.committee:
        other = load_calculator(name)
        others[name] = profile([freeze(a, other) for a in images])[1]
        o = barriers(others[name])
        lines.append(f"Same path, {name}: forward {o['forward']:.4f} eV, reverse {o['reverse']:.4f} eV")
    if args.calm and gamma[0] is not None:
        out = [i for i, g in enumerate(gamma) if g > 1]
        lines.append(f"Largest γ        : {max(gamma):.2f}" +
                     (f"  WARNING: images {', '.join(f'{i:02d}' for i in out)} are outside the training data (γ > 1)"
                      if out else "  (all images inside the training data)"))

    with open("neb.dat", "w", encoding="utf-8") as f:
        f.write("# image  path_A  energy_eV  fmax_eV/A  gamma_max\n")
        for i, a in enumerate(images):
            g = f"{gamma[i]:.3f}" if gamma[i] is not None else "-"
            fm = np.linalg.norm(a.get_forces(), axis=1).max()
            f.write(f"{i:5d} {s[i]:10.4f} {e[i]:12.6f} {fm:10.4f} {g:>8}\n")
    with open("neb_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    write_images(images)
    plot(s, e, images, f"Ea = {b['forward']:.3f} eV (reverse {b['reverse']:.3f})", args.model, others)
    print("\n" + "\n".join(lines))
    print("\nWritten: neb.dat, neb.png, neb_summary.txt, neb_images/")


if __name__ == "__main__":
    main()
