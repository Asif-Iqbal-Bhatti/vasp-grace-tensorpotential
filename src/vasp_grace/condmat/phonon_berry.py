#!/usr/bin/env python3
"""
phonon_berry.py

Phonon Zak phase and Berry curvature with GRACE MLIP.

Computes the Zak phase (Berry phase along a straight line that crosses the whole
Brillouin zone) for each phonon band or group of touching bands.

Physics background
------------------
The Zak phase along a line from k₀ to its equivalent point k₀ + G:

    γ = -Im ln ∏ⱼ det ⟨u(kⱼ) | u(kⱼ₊₁)⟩

where the columns of u(k) are the phonon eigenvectors of a group of bands. Bands that
touch along the line, such as the three acoustic bands at Γ, only have a phase together.
If the crystal has an inversion centre and positions are measured from it, γ is 0 or π.
From another inversion centre of the same crystal 0 and π can change places, so only
differences between bands, or between two crystals, have a meaning: where γ changes from
0 to π between two crystals, a boundary between them can hold a vibration in the gap.

This module also computes the Berry curvature Ωₙ(k) on a kx-ky plane with the
lattice plaquette method (gauge invariant), which sums to the plane's Chern
number. With time-reversal symmetry, phonon Chern numbers vanish on the planes
through Γ; a difference between two parallel planes counts the Weyl charge
between them (see grace-topo-phonons --search for the nodes themselves).

Usage
-----
    # Zak phase of all bands along the line from Γ through X to the next Γ
    grace-phonon-berry --poscar POSCAR --model GRACE-2L-OAM

    # Custom path and resolution
    grace-phonon-berry --poscar POSCAR --model GRACE-2L-OAM \\
                           --path GXG --nkpts 200

    # Compute Berry curvature on a 2D kx-ky mesh
    grace-phonon-berry --poscar POSCAR --model GRACE-2L-OAM \\
                           --curvature --nkx 30 --nky 30

Outputs
-------
    phonon_zak.dat          band index, Zak phase (rad), Zak phase (°), class
    phonon_zak.png          bar chart of Zak phases per band
    phonon_berry_curv.dat   kx, ky, band, Ω(k) [if --curvature]
    phonon_chern.dat        band, Chern number (integrated Ω) [if --curvature]
    phonon_chern.png        Berry curvature map [if --curvature]
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from ase.io import read

try:
    from ..calculator import load_calculator
    from .phonon_tools import (ase_phonons, band_groups, chern_on_torus, eigensystem,
                               plaquette_flux_map, have_phonopy, phonopy_phonons)
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator
    from vasp_grace.condmat.phonon_tools import (ase_phonons, band_groups, chern_on_torus, eigensystem,
                                                 plaquette_flux_map, have_phonopy,
                                                 phonopy_phonons)


# ──────────────────────────────────────────────────────────────────────────────
# Model + phonon setup
# ──────────────────────────────────────────────────────────────────────────────

def build_phonon_object(atoms, calc, supercell=(3, 3, 3), delta=0.015):
    """Force constants from finite displacements with ASE."""
    print("Running finite-displacement calculations...")
    return ase_phonons(atoms, calc, supercell, delta)


# ──────────────────────────────────────────────────────────────────────────────
# Line through the Brillouin zone
# ──────────────────────────────────────────────────────────────────────────────

def build_bz_path(atoms, path_str, n_kpts):
    """
    Straight line for the Zak phase, from the first special point through the second one
    until it reaches an equivalent of the first ('GXG': Γ, X, next Γ). Going back the
    same way would undo the phase and always give zero.

    Returns q_pts (n_kpts, 3) without the end point, and the reciprocal lattice vector
    between start and end.
    """
    points = atoms.cell.bandpath(path_str, npoints=0).kpts
    if len(points) < 2 or np.allclose(points[0], points[1]):
        raise ValueError(f"--path {path_str}: two different special points are needed")
    start, step = points[0], points[1] - points[0]
    for n in range(1, 13):
        if np.allclose(n * step, np.round(n * step), atol=1e-6):
            break
    else:
        raise ValueError(f"--path {path_str}: this line does not come back to an equivalent point")
    G = np.round(n * step)
    return start + np.arange(n_kpts)[:, None] / n_kpts * G, G


def inversion_centre(atoms, symprec=1e-3):
    """Fractional coordinates of an inversion centre of the crystal, or None."""
    import spglib
    sym = spglib.get_symmetry((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=symprec)
    for R, t in zip(sym["rotations"], sym["translations"]):
        if np.array_equal(R, -np.eye(3, dtype=int)):
            return t / 2
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Zak phase
# ──────────────────────────────────────────────────────────────────────────────

def compute_zak_phases(ph, q_pts, G, positions, origin=(0.0, 0.0, 0.0)):
    """
    Zak phase of every band along the closed line q_pts -> q_pts[0] + G (Wilson loop)

        γ = -Im ln ∏_j det ⟨u(k_j)|u(k_j+1)⟩

    with the atomic positions, measured from `origin`, in the phase of the eigenvectors.
    With the origin on an inversion centre γ is 0 or π. Bands that touch along the line
    form a group; det runs over the group and each of its bands is given the phase of
    the whole group.

    positions: fractional coordinates of the atoms.
    Returns nus (points, bands) in THz, zak (bands,) in (-π, π], groups (lists of bands).
    """
    print(f"Computing phonon eigenvectors at {len(q_pts)} k-points...")
    nus, vecs = zip(*(eigensystem(ph, q) for q in q_pts))
    # D(q) is periodic, so the end point has exactly the eigenvectors of the start
    qs, vecs = np.vstack([q_pts, q_pts[0] + G]), list(vecs) + [vecs[0]]
    r = np.repeat(np.asarray(positions) - np.asarray(origin), 3, axis=0)
    u = [np.exp(-2j * np.pi * (r @ q))[:, None] * v for q, v in zip(qs, vecs)]
    links = [a.conj().T @ b for a, b in zip(u[:-1], u[1:])]
    nus = np.array(nus)
    groups = band_groups(nus, links)
    zak = np.zeros(nus.shape[1])
    for g in groups:
        loop = 1.0 + 0j
        for m in links:
            d = np.linalg.det(m[np.ix_(g, g)])
            loop *= d / abs(d) if abs(d) > 1e-12 else 1.0
        zak[g] = -np.angle(loop)
    return nus, zak, groups


def band_label(g):
    return f"{g[0]}" if len(g) == 1 else f"{g[0]}-{g[-1]}"


def classify_zak(gamma):
    """Classify Zak phase: trivial (≈0) or topological (≈π)."""
    g = abs(gamma) % (2 * np.pi)
    if g < 0.3 or g > 2 * np.pi - 0.3:
        return "trivial (γ≈0)"
    elif abs(g - np.pi) < 0.3:
        return "topological (γ≈π)"
    else:
        return f"intermediate (γ={np.degrees(gamma):.1f}°)"


# ──────────────────────────────────────────────────────────────────────────────
# Berry curvature on a 2D k-mesh
# ──────────────────────────────────────────────────────────────────────────────

def build_2d_kmesh(atoms, nkx, nky, kz=0.0):
    """
    Build a uniform kx-ky mesh in the first BZ.
    Returns (nkx*nky, 3) array of k-points in fractional coords.
    """
    kx = np.linspace(0, 1, nkx, endpoint=False)
    ky = np.linspace(0, 1, nky, endpoint=False)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    q = np.zeros((nkx * nky, 3))
    q[:, 0] = KX.ravel()
    q[:, 1] = KY.ravel()
    q[:, 2] = kz
    return q, KX, KY


def compute_berry_curvature_2d(ph, atoms, nkx, nky, dk=None):
    """
    Berry curvature Ωₙ(k) on a periodic kx-ky mesh (reduced coordinates), and Chern numbers.

    Uses lattice plaquette fluxes (Fukui–Hatsugai–Suzuki): the flux through each
    mesh cell comes from overlaps of neighbouring eigenvectors, so it does not
    depend on their arbitrary phases, and the sum over the mesh gives integer
    Chern numbers. Ω is the flux divided by the cell area. `dk` is no longer used.

    Bands that touch somewhere on the plane have a Chern number only together.

    Returns
    -------
    Omega : (n_modes, nkx, nky) Berry curvature
    chern : (n_modes,) Chern number of the group of each band
    groups : lists of bands
    """
    q, KX, KY = build_2d_kmesh(atoms, nkx, nky)
    print(f"Computing Berry curvature on {nkx}×{nky} k-mesh (lattice plaquette method)...")
    nus, vecs = zip(*(eigensystem(ph, qi) for qi in q))
    grid = [[vecs[ix * nky + iy] for iy in range(nky)] for ix in range(nkx)]
    links = [grid[i][j].conj().T @ grid[a % nkx][b % nky]
             for i in range(nkx) for j in range(nky) for a, b in ((i + 1, j), (i, j + 1))]
    groups = band_groups(np.array(nus), links)
    n_modes = vecs[0].shape[1]
    chern = np.zeros(n_modes)
    for g in groups:
        chern[g] = chern_on_torus(grid, g)
    area = (1.0 / nkx) * (1.0 / nky)
    return np.array([plaquette_flux_map(grid, band) / area for band in range(n_modes)]), chern, groups


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def write_zak(zak, groups, filename="phonon_zak.dat"):
    with open(filename, "w") as f:
        f.write("# Bands that touch along the line share one phase: the phase of the whole group\n")
        f.write(f"{'#band':>6}  {'zak(rad)':>12}  {'zak(deg)':>12}  {'group':>8}  {'class':>30}\n")
        for group in groups:
            for n in group:
                f.write(f"{n:6d}  {zak[n]:12.6f}  {np.degrees(zak[n]):12.4f}  {band_label(group):>8}  "
                        f"{classify_zak(zak[n]):>30}\n")
    print(f"Wrote {filename}")


def plot_zak(zak, omega_at_start, filename="phonon_zak.png"):
    """Bar chart: Zak phase per band, colour-coded by trivial/topological."""
    n_modes = len(zak)
    colors = []
    for g in zak:
        gm = abs(g) % (2 * np.pi)
        if abs(gm - np.pi) < 0.3:
            colors.append("tomato")
        elif gm < 0.3 or gm > 2 * np.pi - 0.3:
            colors.append("steelblue")
        else:
            colors.append("gold")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.bar(range(n_modes), np.degrees(zak), color=colors, edgecolor="k", lw=0.4)
    ax.axhline(180, ls="--", c="tomato", lw=0.8, label="γ = π (topological)")
    ax.axhline(0,   ls="--", c="steelblue", lw=0.8, label="γ = 0 (trivial)")
    ax.set_xlabel("Band index")
    ax.set_ylabel("Zak phase (°)")
    ax.set_title("Phonon Zak phases")
    ax.legend(fontsize=8)

    # Frequency at the start of the line vs Zak phase scatter
    ax2 = axes[1]
    sc = ax2.scatter(np.degrees(zak), omega_at_start, c=np.degrees(zak),
                     cmap="RdBu_r", vmin=-190, vmax=190, s=30)
    plt.colorbar(sc, ax=ax2, label="Zak phase (°)")
    ax2.set_xlabel("Zak phase (°)")
    ax2.set_ylabel("Frequency at the start (THz)")
    ax2.set_title("Frequency vs Zak phase")

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Wrote {filename}")


def write_curvature(Omega, nkx, nky, filename="phonon_berry_curv.dat"):
    n_modes = Omega.shape[0]
    with open(filename, "w") as f:
        f.write(f"{'#kx_frac':>10}  {'ky_frac':>10}  {'band':>6}  {'Omega':>14}\n")
        for ix in range(nkx):
            for iy in range(nky):
                kx = ix / nkx
                ky = iy / nky
                for band in range(n_modes):
                    f.write(f"{kx:10.6f}  {ky:10.6f}  {band:6d}  "
                            f"{Omega[band, ix, iy]:14.8f}\n")
    print(f"Wrote {filename}")


def write_chern(chern, groups, filename="phonon_chern.dat"):
    with open(filename, "w") as f:
        f.write("# Bands that touch on the plane share one Chern number: that of the whole group\n")
        f.write(f"{'#band':>6}  {'Chern':>12}  {'Chern_int':>12}  {'group':>8}\n")
        for group in groups:
            for n in group:
                f.write(f"{n:6d}  {chern[n]:12.6f}  {int(round(chern[n])):12d}  {band_label(group):>8}\n")
    print(f"Wrote {filename}")


def plot_chern(Omega, chern, nkx, nky, n_bands_show=6, filename="phonon_chern.png"):
    """Plot Berry curvature map for a few bands."""
    show = min(n_bands_show, Omega.shape[0])
    cols = 3
    rows = (show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    axes = np.array(axes).ravel()

    kx = np.linspace(0, 1, nkx, endpoint=False)
    ky = np.linspace(0, 1, nky, endpoint=False)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    for b in range(show):
        ax = axes[b]
        data = Omega[b]
        vmax = max(abs(data.max()), abs(data.min()), 1e-10)
        pcm = ax.pcolormesh(KX, KY, data, cmap="RdBu_r",
                            vmin=-vmax, vmax=vmax, shading="auto")
        plt.colorbar(pcm, ax=ax, label="Ω(k)")
        ax.set_title(f"Band {b}  C={chern[b]:.2f}", fontsize=9)
        ax.set_xlabel("kx"); ax.set_ylabel("ky")

    for b in range(show, len(axes)):
        axes[b].set_visible(False)

    fig.suptitle("Phonon Berry curvature", fontsize=12)
    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Wrote {filename}")


def write_summary(zak, groups, line, origin, chern, chern_groups, n_imaginary, filename="phonon_berry_summary.txt"):
    n_topo = sum(1 for g in groups if abs(abs(zak[g[0]]) - np.pi) < 0.3)
    with open(filename, "w") as f:
        f.write("Phonon Berry phase / Zak phase summary\n")
        f.write("=" * 42 + "\n")
        f.write(f"Line                   : {line}\n")
        if origin is None:
            f.write("Inversion centre       : none, so a phase can have any value\n")
        else:
            f.write(f"Inversion centre       : {np.round(origin, 4).tolist()} (phases are measured from here;\n"
                    "                         from another centre 0 and π can change places)\n")
        f.write(f"Phonon bands           : {len(zak)}, in {len(groups)} separate groups\n")
        f.write(f"Unstable modes         : {n_imaginary}\n")
        f.write(f"Groups with γ≈π        : {n_topo}\n")
        if chern is not None:
            f.write(f"Groups with Chern ≠ 0  : {sum(1 for g in chern_groups if round(chern[g[0]]) != 0)}\n")
        f.write("\nZak phases:\n")
        f.write(f"  {'bands':>8}  {'γ (°)':>10}  {'class':>30}\n")
        for g in groups:
            f.write(f"  {band_label(g):>8}  {np.degrees(zak[g[0]]):10.2f}  {classify_zak(zak[g[0]]):>30}\n")
    print(f"Wrote {filename}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phonon Zak phase and Berry curvature with GRACE MLIP."
    )
    parser.add_argument("--poscar",    default="POSCAR",       help="Unit cell POSCAR.")
    parser.add_argument("--model",     default="GRACE-2L-OAM", help="GRACE model.")
    parser.add_argument("--path",      default="GXG",
                        help="Line for the Zak phase: from the first special point through the second one until "
                             "the zone closes (default: GXG).")
    parser.add_argument("--nkpts",     type=int, default=200,
                        help="k-points along path (default: 200).")
    parser.add_argument("--supercell", type=int, nargs=3, default=[3, 3, 3],
                        metavar=("Nx", "Ny", "Nz"),
                        help="Phonon supercell (default: 3 3 3).")
    parser.add_argument("--delta",     type=float, default=0.015,
                        help="Displacement amplitude in Å (default: 0.015).")
    parser.add_argument("--fc", choices=["phonopy", "ase"], default=None,
                        help="Force constants: phonopy (space-group symmetrized, the default when "
                             "phonopy is installed) or ase (finite displacements, cached in phonon/).")
    parser.add_argument("--curvature", action="store_true",
                        help="Compute Berry curvature Ω(k) on a 2D kx-ky mesh.")
    parser.add_argument("--nkx",       type=int, default=20,
                        help="k-points along kx for curvature mesh (default: 20).")
    parser.add_argument("--nky",       type=int, default=20,
                        help="k-points along ky for curvature mesh (default: 20).")
    parser.add_argument("--dk",        type=float, default=0.005,
                        help="Unused; kept for compatibility (curvature now uses lattice plaquettes).")
    args = parser.parse_args()

    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)

    atoms = read(args.poscar, format="vasp")
    calc  = load_calculator(args.model)
    fc = args.fc or ("phonopy" if have_phonopy() else "ase")
    if fc == "phonopy":
        ph = phonopy_phonons(atoms, calc, tuple(args.supercell), args.delta)
    else:
        ph = build_phonon_object(atoms, calc, tuple(args.supercell), args.delta)
    print(f"Force constants: {fc}")

    # ── Zak phase ──────────────────────────────────────────────────────────────
    q_pts, G = build_bz_path(atoms, args.path, args.nkpts)
    origin = inversion_centre(atoms)
    omega, zak, groups = compute_zak_phases(ph, q_pts, G, atoms.get_scaled_positions(),
                                            origin if origin is not None else np.zeros(3))
    n_imaginary = int(np.sum(omega < -0.05))        # around zero is rounding of the acoustic modes
    line = f"{np.round(q_pts[0], 4).tolist()} to {np.round(q_pts[0] + G, 4).tolist()} (reciprocal cell)"
    print(f"Modes: {omega.shape[1]}  |  Unstable: {n_imaginary}")
    print(f"Line: {line}")
    print("Inversion centre: " + ("none, a phase can have any value" if origin is None
                                  else str(np.round(origin, 4).tolist())))

    print(f"\n{'Bands':>8}  {'Zak (°)':>10}  {'Classification':>30}")
    print("-" * 52)
    for g in groups:
        print(f"{band_label(g):>8}  {np.degrees(zak[g[0]]):10.2f}  {classify_zak(zak[g[0]]):>30}")

    write_zak(zak, groups)
    plot_zak(zak, omega[0])

    # ── Berry curvature (optional) ─────────────────────────────────────────────
    chern = chern_groups = None
    if args.curvature:
        print(f"\nComputing Berry curvature on {args.nkx}×{args.nky} mesh...")
        Omega, chern, chern_groups = compute_berry_curvature_2d(ph, atoms, args.nkx, args.nky)
        print("\nChern numbers (zero for every group while the forces keep time reversal):")
        for g in chern_groups:
            print(f"  Bands {band_label(g):>8}: C = {chern[g[0]]:.4f}")
        write_curvature(Omega, args.nkx, args.nky)
        write_chern(chern, chern_groups)
        plot_chern(Omega, chern, args.nkx, args.nky)

    write_summary(zak, groups, line, origin, chern, chern_groups, n_imaginary)


if __name__ == "__main__":
    main()
