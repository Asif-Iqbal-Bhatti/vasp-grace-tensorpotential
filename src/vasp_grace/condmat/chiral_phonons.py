#!/usr/bin/env python3
"""
chiral_phonons.py

Phonon angular momentum: which lattice vibrations are circular, and in which sense.

In a phonon mode every atom moves on an ellipse. The angular momentum of mode ν at
wavevector q, per phonon and in units of ħ, is

    l(q, ν) = Σ_κ  e_κ* · M e_κ ,   (M_α)_βγ = -i ε_αβγ ,

with e the normalized eigenvector: L. Zhang and Q. Niu, PRL 112, 085503 (2014) and
PRL 115, 115502 (2015). l_z = +1 is a pure counter-clockwise motion seen from +z.

What symmetry says
    - Time reversal: l(-q) = -l(q). The helicity below is the same at q and -q.
    - Inversion as well as time reversal: l = 0 for every non-degenerate mode.
    - The sum of l over all modes at one q is zero.
    - The helicity h = l · q/|q| is what distinguishes the two enantiomers of a
      chiral crystal: the mirror image has the same frequencies and opposite h.

Degenerate modes can be combined freely, so their individual l has no meaning.
Within a degenerate set the modes shown are those that diagonalize the component
printed, and they are marked with their degeneracy. A pair with ±h there is found
in achiral crystals too (two transverse modes along a rotation axis).

Usage
-----
    grace-chiral-phonons --poscar POSCAR --path GA              # helicity on a path
    grace-chiral-phonons --poscar POSCAR --path GKM --axis z    # l_z instead
    grace-chiral-phonons --poscar POSCAR --q 0 0 0.25           # every mode at one q

Outputs
-------
    chiral_phonons.dat       q, band, frequency, l_x l_y l_z, value plotted, degeneracy
    chiral_phonons.png       bands coloured by helicity (or l along --axis)
    chiral_phonons.txt       strongest circular modes, or every mode at the given q
"""

import os
import sys
import argparse
import numpy as np
from ase.io import read

try:
    from ..calculator import load_calculator, DEFAULT_MODEL
    from .chirality import chirality_report
    from .phonon_tools import eigensystem, have_phonopy, phonopy_phonons
    from .topological_phonons import build_phonon_object
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator, DEFAULT_MODEL
    from vasp_grace.condmat.chirality import chirality_report
    from vasp_grace.condmat.phonon_tools import eigensystem, have_phonopy, phonopy_phonons
    from vasp_grace.condmat.topological_phonons import build_phonon_object

EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1
M = -1j * EPS                                   # M[α] acts on the x, y, z of one atom


def spin_matrices(vecs):
    """⟨m| M_α |n⟩ (3, bands, bands) for eigenvectors in columns, vecs (3N, bands)."""
    e = vecs.reshape(-1, 3, vecs.shape[1])
    return np.einsum("kbm,abc,kcn->amn", e.conj(), M, e, optimize=True)


def degenerate_sets(nu, tol):
    """Lists of consecutive bands closer than tol (THz)."""
    sets = [[0]]
    for i in range(1, len(nu)):
        if nu[i] - nu[i - 1] < tol:
            sets[-1].append(i)
        else:
            sets.append([i])
    return sets


def angular_momentum(nu, vecs, axis, tol=1e-3):
    """
    l (bands, 3) in units of ħ, its component along the unit vector `axis`, and the
    degeneracy of each band. Degenerate sets are rotated to diagonalize that component.
    """
    axis = np.asarray(axis, dtype=float)
    vecs = vecs.copy()
    degeneracy = np.ones(len(nu), dtype=int)
    for s in degenerate_sets(nu, tol):
        degeneracy[s] = len(s)
        if len(s) > 1:
            S = np.tensordot(axis, spin_matrices(vecs[:, s]), axes=1)
            vecs[:, s] = vecs[:, s] @ np.linalg.eigh(S)[1]
    l = np.real(np.einsum("ann->na", spin_matrices(vecs)))
    return l, l @ axis, degeneracy


def direction(q_red, reciprocal, axis):
    """Unit vector the angular momentum is projected on, or None at Γ for the helicity."""
    if axis != "q":
        return np.eye(3)["xyz".index(axis)]
    q = np.asarray(q_red) @ reciprocal
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else None


def bands(ph, atoms, qs, axis="q", tol=1e-3):
    """Rows for each q: dict(q, nu, l, value, degeneracy). At Γ the helicity is undefined (nan)."""
    rec = np.asarray(atoms.cell.reciprocal())
    rows = []
    for q in qs:
        nu, vecs = eigensystem(ph, q)
        d = direction(q, rec, axis)
        l, value, deg = angular_momentum(nu, vecs, [0, 0, 1] if d is None else d, tol)
        rows.append({"q": np.asarray(q, dtype=float), "nu": nu, "l": l, "degeneracy": deg,
                     "value": np.full(len(nu), np.nan) if d is None else value})
    return rows


def lowest_commensurate(ph, supercell):
    """Lowest frequency (THz) at the wavevectors that fit into the supercell. Only there
    are the frequencies exact; anywhere else they are interpolated."""
    return min(eigensystem(ph, np.array(n) / supercell)[0].min() for n in np.ndindex(*supercell))


def plot(rows, x, special, label):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    nu = np.array([r["nu"] for r in rows])
    val = np.array([r["value"] for r in rows])
    ax.plot(x, nu, color="0.8", lw=0.6, zorder=1)
    pts = ax.scatter(np.repeat(x, nu.shape[1]), nu.ravel(), c=np.nan_to_num(val.ravel()), s=9,
                     cmap="coolwarm", vmin=-1, vmax=1, zorder=2)
    fig.colorbar(pts, ax=ax, label=label)
    for pos, _ in special:
        ax.axvline(pos, color="0.6", lw=0.6)
    ax.set_xticks([p for p, _ in special], [n.replace("G", "Γ") for _, n in special])
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set(ylabel="Frequency (THz)", xlim=(x[0], x[-1]))
    fig.tight_layout()
    fig.savefig("chiral_phonons.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Phonon angular momentum and helicity from a GRACE potential.")
    p.add_argument("--poscar", default="POSCAR", help="Relaxed primitive cell (default: POSCAR).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--supercell", type=int, nargs=3, default=[3, 3, 3], help="Phonon supercell (default: 3 3 3). Two-layer GRACE models couple atoms "
                        "about 12 Å apart, so along the path use as many cells as you can afford.")
    p.add_argument("--delta", type=float, default=0.01, help="Finite displacement in Å (default: 0.01).")
    p.add_argument("--path", help="Path of special points, e.g. GA or GKM (default: ASE's path for the lattice).")
    p.add_argument("--nkpts", type=int, default=101, help="Points on the path (default: 101).")
    p.add_argument("--q", type=float, nargs=3, action="append", metavar=("Q1", "Q2", "Q3"),
                   help="Print every mode at this reduced wavevector instead of a path (repeatable).")
    p.add_argument("--axis", choices=("q", "x", "y", "z"), default="q",
                   help="q: helicity l·q/|q| (default). x, y, z: that Cartesian component of l.")
    p.add_argument("--degen_tol", type=float, help="Degeneracy tolerance in THz (default: 0.001, or 0.05 with ASE).")
    args = p.parse_args()
    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)

    atoms = read(args.poscar, format="vasp")
    calc = load_calculator(args.model)
    if have_phonopy():
        ph, tol = phonopy_phonons(atoms, calc, tuple(args.supercell), args.delta), 1e-3
    else:
        ph, tol = build_phonon_object(atoms, calc, tuple(args.supercell), args.delta), 0.05
        print("phonopy not found: ASE force constants, less exact at degeneracies")
    tol = args.degen_tol or tol

    if args.q:
        qs, x, special = [np.array(q) for q in args.q], None, None
    else:
        path = atoms.cell.bandpath(args.path, npoints=args.nkpts)
        qs = path.kpts
        x, ticks, names = path.get_linear_kpoint_axis()
        special = list(zip(ticks, names))
    rows = bands(ph, atoms, qs, args.axis, tol)
    name = "helicity" if args.axis == "q" else f"l_{args.axis}"

    with open("chiral_phonons.dat", "w", encoding="utf-8") as f:
        f.write(f"# q1 q2 q3  band  freq_THz  l_x l_y l_z (hbar)  {name}  degeneracy\n")
        for r in rows:
            for b in range(len(r["nu"])):
                f.write("%9.5f %9.5f %9.5f " % tuple(r["q"]) + f"{b:4d} {r['nu'][b]:10.4f} "
                        + "%8.4f %8.4f %8.4f " % tuple(r["l"][b]) + f"{r['value'][b]:8.4f} {r['degeneracy'][b]:3d}\n")

    chir = chirality_report(atoms) or {}
    centro = any(np.array_equal(R, -np.eye(3)) for R in _rotations(atoms))
    single = [(abs(r["value"][b]), r, b) for r in rows for b in range(len(r["nu"]))
              if r["degeneracy"][b] == 1 and np.isfinite(r["value"][b])]
    single.sort(key=lambda s: -s[0])
    lines = [f"Structure: {atoms.get_chemical_formula()}, {chir.get('sg_symbol', '?')} (#{chir.get('sg_number', '?')}), "
             + ("has inversion: l = 0 for non-degenerate modes" if centro else "no inversion: circular modes allowed")]
    low = min(r["nu"].min() for r in rows)
    if low < -0.1:
        exact = lowest_commensurate(ph, tuple(args.supercell))
        lines.append(f"WARNING: imaginary modes down to {low:.2f} THz. " + (
            f"They are also there at wavevectors that fit into the supercell ({exact:.2f} THz): the structure is "
            "not a minimum of this model, relax it first" if exact < -0.1 else
            "None at the wavevectors that fit into the supercell, where frequencies are exact: this is "
            "interpolation from a supercell that is too small, enlarge it along q"))
    if args.q:
        for r in rows:
            lines += ["", "q = (%.4f, %.4f, %.4f)" % tuple(r["q"]), f"  band   THz        l_x     l_y     l_z   {name}   degeneracy"]
            lines += [f"  {b:4d} {r['nu'][b]:8.3f}   " + "%7.3f %7.3f %7.3f" % tuple(r["l"][b])
                      + f"  {r['value'][b]:7.3f}   {r['degeneracy'][b]}" for b in range(len(r["nu"]))]
    elif not single or single[0][0] < 1e-2:
        lines.append("No circular non-degenerate modes on this path.")
    else:
        lines += ["", f"Largest |{name}| of non-degenerate modes (best point of each band):"]
        seen = set()
        for v, r, b in single:
            if b not in seen and len(seen) < 8 and v > 1e-2:
                seen.add(b)
                lines.append(f"  band {b:3d}  {r['nu'][b]:8.3f} THz  {name} = {r['value'][b]:+.3f}  at q = (%.3f, %.3f, %.3f)" % tuple(r["q"]))
    with open("chiral_phonons.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    if not args.q:
        plot(rows, x, special, "helicity l·q/|q| (ħ)" if args.axis == "q" else f"l_{args.axis} (ħ)")
    print("\nWritten: chiral_phonons.dat, chiral_phonons.txt" + ("" if args.q else ", chiral_phonons.png"))


def _rotations(atoms, symprec=1e-3):
    import spglib
    ds = spglib.get_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=symprec)
    return [] if ds is None else [np.asarray(R, dtype=int) for R in ds.rotations]


if __name__ == "__main__":
    main()
