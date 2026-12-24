#!/usr/bin/env python3
"""
light.py

What does a laser pulse do to a crystal? Predicts the structure that appears while
an infrared phonon is driven by light (nonlinear phononics).

Method
------
A terahertz or mid-infrared pulse makes one infrared-active phonon Q oscillate. The
crystal is anharmonic, so this oscillation also pushes every other mode k with a
force that does not average to zero,

    V = ... + g_k Q² Q_k ,     ⟨Q_k⟩ = -g_k ⟨Q²⟩ / ω_k² ,

and the atoms sit at displaced positions as long as Q oscillates (picoseconds).
The displaced structure can have a new symmetry: in BPO4 it is chiral, and turning
the polarization of the light by 90° gives the other hand.

    1. Relax the primitive cell with its space group kept, phonons at Γ.
    2. Find the infrared-active modes from the symmetry of the crystal.
    3. For each one, get all g_k at once from the forces at +Q, 0 and -Q.
    4. Displacements for a given absorbed energy density. A mode with frequency ω and
       energy E has ⟨Q²⟩ = E / ω², so no Born charges are needed.
    5. New space group, and the handed part of the displacement: the part that
       changes sign under every mirror and rotoinversion of the crystal.

A degenerate mode can be driven along any direction. By default the direction with
the largest handed response is used, or the largest response if none is handed.
--pol sets the polarization of the light instead. That needs atomic charges to turn
the polarization into a direction; they are estimated from electronegativities
unless --charges gives them. In most crystal classes symmetry fixes the direction
and the charges do not matter; the tool says when they do.

Usage
-----
    grace-light --poscar POSCAR                       # every infrared mode
    grace-light --poscar POSCAR --energy 0.2          # absorbed energy, meV/Å³
    grace-light --poscar POSCAR --pol 1 0 0 --charges P=5 B=3 O=-2

Outputs
-------
    light.dat              pump frequency, displacements, new space group, chirality
    light_couplings.dat    g_k of every pumped mode with every other mode
    light_modes/POSCAR_*   structure under each pump
    light.png, light_summary.txt

Limits: fixed cell (true for the first picoseconds), cubic coupling only, one mode
pumped on resonance, no electronic excitation. How strongly light couples to a mode
needs Born charges from DFT.

References: M. Först et al., Nat. Phys. 7, 854 (2011) (mechanism); C. P. Romao and
D. M. Juraschek, ACS Nano 18, 29550 (2024) (chirality from phonons); Z. Zeng et al.,
Science 387, 431 (2025) (BPO4 experiment).
"""

import os
import sys
import argparse
import numpy as np
import spglib
from ase import Atoms, units
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS
from scipy.optimize import minimize

try:
    from ..calculator import load_calculator, DEFAULT_MODEL
    from .chirality import chirality_report
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator, DEFAULT_MODEL
    from vasp_grace.condmat.chirality import chirality_report

# sqrt(eV / Å² / amu) -> THz
SQRT_TO_THZ = np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi) / 1e12
THZ_TO_CM = 33.35641

PAULING = dict(
    H=2.20, Li=0.98, Be=1.57, B=2.04, C=2.55, N=3.04, O=3.44, F=3.98, Na=0.93, Mg=1.31, Al=1.61, Si=1.90,
    P=2.19, S=2.58, Cl=3.16, K=0.82, Ca=1.00, Sc=1.36, Ti=1.54, V=1.63, Cr=1.66, Mn=1.55, Fe=1.83, Co=1.88,
    Ni=1.91, Cu=1.90, Zn=1.65, Ga=1.81, Ge=2.01, As=2.18, Se=2.55, Br=2.96, Rb=0.82, Sr=0.95, Y=1.22, Zr=1.33,
    Nb=1.60, Mo=2.16, Ag=1.93, Cd=1.69, In=1.78, Sn=1.96, Sb=2.05, Te=2.10, I=2.66, Cs=0.79, Ba=0.89, La=1.10,
    Hf=1.30, Ta=1.50, W=2.36, Au=2.54, Hg=2.00, Tl=1.62, Pb=2.33, Bi=2.02)


# ──────────────────────────────────────────────────────────────────────────────
# Structure and symmetry
# ──────────────────────────────────────────────────────────────────────────────

def primitive(atoms, symprec=1e-3):
    """Primitive cell; a larger cell would add zone-boundary modes at Γ."""
    out = spglib.standardize_cell((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
                                  to_primitive=True, no_idealize=False, symprec=symprec)
    if out is None:
        raise ValueError("spglib could not determine the symmetry of the structure")
    return Atoms(cell=out[0], scaled_positions=out[1], numbers=out[2], pbc=True)


def relax(atoms, calc, fmax=1e-3, steps=300):
    a = atoms.copy()
    a.calc = calc
    a.set_constraint(FixSymmetry(a, symprec=1e-3))
    ok = bool(BFGS(FrechetCellFilter(a), logfile=None).run(fmax=fmax, steps=steps))
    a.set_constraint()
    return a, ok


def operations(atoms, symprec=1e-3):
    """Space-group operations as (R, D): the Cartesian 3x3 rotation R, and the matrix D
    (3N, 3N) that acts on a displacement field with the period of the cell."""
    s, n = atoms.get_scaled_positions(), len(atoms)
    sym = spglib.get_symmetry((atoms.cell.array, s, atoms.numbers), symprec=symprec)
    C = atoms.cell.array.T
    out = []
    for W, t in zip(sym["rotations"], sym["translations"]):
        R = C @ W @ np.linalg.inv(C)
        D = np.zeros((3 * n, 3 * n))
        for i in range(n):
            d = s - (W @ s[i] + t)
            j = int(np.argmin(((d - np.round(d))**2).sum(axis=1)))
            D[3 * j:3 * j + 3, 3 * i:3 * i + 3] = R
        out.append((R, D))
    return out


def handed_part(u, ops):
    """The part of the displacement u (3N) that is unchanged by every proper operation
    and changes sign under every improper one: zero unless the crystal turns chiral."""
    return sum(round(np.linalg.det(R)) * (D @ u) for R, D in ops) / len(ops)


# ──────────────────────────────────────────────────────────────────────────────
# Modes at Γ
# ──────────────────────────────────────────────────────────────────────────────

class GammaModes:
    """Phonons at Γ, and the forces that displaced atoms feel, for one crystal."""

    def __init__(self, atoms, calc, delta=0.01, degenerate=1e-3):
        self.atoms = atoms.copy()
        self.atoms.calc = calc
        self.r0 = atoms.positions.copy()
        self.root_m = np.repeat(np.sqrt(atoms.get_masses()), 3)
        self.ops = operations(atoms)
        n = len(self.root_m)
        self.f0 = self.forces(np.zeros(n))
        H = np.array([(self.forces(-d) - self.forces(d)) / (2 * delta) for d in delta * np.eye(n)])
        H = 0.5 * (H + H.T)
        H = sum(D.T @ H @ D for _, D in self.ops) / len(self.ops)          # exact degeneracies
        # without the three translations
        shift = self.root_m[:, None] * np.tile(np.eye(3), (n // 3, 1))
        shift /= np.linalg.norm(shift, axis=0)
        P = np.linalg.svd(np.eye(n) - shift @ shift.T)[0][:, :n - 3]
        w2, vec = np.linalg.eigh(P.T @ (H / np.outer(self.root_m, self.root_m)) @ P)
        self.w2, self.vecs = w2, P @ vec                                   # eV/Å²/amu; columns
        self.thz = np.sign(w2) * np.sqrt(np.abs(w2)) * SQRT_TO_THZ
        self.sets = self.split(degenerate)
        self.infrared = [self.contains_vector(s) for s in self.sets]

    def split(self, tol):
        """
        Lists of modes that symmetry makes degenerate. Modes that share a frequency by
        accident are separated with a random matrix that has the crystal's symmetry: it
        is constant on modes that belong together and different on the others.
        """
        n = len(self.root_m)
        X = np.random.default_rng(0).normal(size=(n, n))
        X = sum(D.T @ (X + X.T) @ D for _, D in self.ops) / len(self.ops)
        sets, i = [], 0
        while i < len(self.thz):
            j = i + 1
            while j < len(self.thz) and self.thz[j] - self.thz[j - 1] < tol:
                j += 1
            x, rot = np.linalg.eigh(self.vecs[:, i:j].T @ X @ self.vecs[:, i:j])
            self.vecs[:, i:j] = self.vecs[:, i:j] @ rot
            cuts = [0, *(np.flatnonzero(np.diff(x) > 1e-6) + 1), j - i]
            sets += [list(range(i + a, i + b)) for a, b in zip(cuts, cuts[1:])]
            i = j
        return sets

    def forces(self, u):
        self.atoms.positions = self.r0 + np.reshape(u, (-1, 3))
        return self.atoms.get_forces().ravel().copy()

    def contains_vector(self, s):
        """True if the modes of set s transform like x, y or z: infrared active."""
        e = self.vecs[:, s]
        return sum(np.trace(e.T @ D @ e) * np.trace(R) for R, D in self.ops) / len(self.ops) > 0.5

    def quadratic_force(self, v, amplitude=0.05):
        """
        q (one number per mode, eV/(Å√amu)³) in F_k = q_k Q², for a mode displacement
        Q along the unit vector v. The coupling is g = -q. Amplitude: largest atomic
        displacement in Å.
        """
        u = v / self.root_m
        Q = amplitude / np.linalg.norm(u.reshape(-1, 3), axis=1).max()
        f = (self.forces(Q * u) + self.forces(-Q * u) - 2 * self.f0) / (2 * Q**2)
        return self.vecs.T @ (f / self.root_m)

    def coupling_tensor(self, s, amplitude=0.05):
        """q_ab (d, d, modes) for the d degenerate modes in s: the force for motion
        along the direction c is Σ c_a c_b q_ab."""
        d = len(s)
        T = np.zeros((d, d, len(self.w2)))
        for a in range(d):
            T[a, a] = self.quadratic_force(self.vecs[:, s[a]], amplitude)
        for a in range(d):
            for b in range(a):
                pair = self.quadratic_force((self.vecs[:, s[a]] + self.vecs[:, s[b]]) / np.sqrt(2), amplitude)
                T[a, b] = T[b, a] = pair - 0.5 * (T[a, a] + T[b, b])
        return T

    def displacement(self, q, w2, energy):
        """Mean atomic displacements (N, 3) in Å while a mode with eigenvalue w2 holds
        `energy` (eV per cell)."""
        return (self.vecs @ (q * energy / w2 / self.w2) / self.root_m).reshape(-1, 3)

    def driven_direction(self, s, pol, charges):
        """Unit vector in the set s that light polarized along `pol` drives, or None."""
        e = (self.vecs[:, s] / self.root_m[:, None]).reshape(-1, 3, len(s))
        c = np.einsum("k,kxa,x->a", charges, e, pol)
        size = np.linalg.norm(c)
        return c / size if size > 1e-6 else None

    def direction_is_fixed(self, s):
        """True if symmetry alone relates the polarization to the driven direction, so
        that atomic charges do not matter (False in classes such as -4 or 3)."""
        e = self.vecs[:, s]
        return sum(np.trace(e.T @ D @ e)**2 for _, D in self.ops) / len(self.ops) < 1.5


def directions(d, n=180):
    """Unit vectors covering the axes ±c of a d-fold degenerate mode."""
    if d == 1:
        return np.ones((1, 1))
    if d == 2:
        t = np.linspace(0, np.pi, n, endpoint=False)
        return np.stack([np.cos(t), np.sin(t)], axis=1)
    k = np.arange(8 * n) + 0.5
    z, t = 1 - k / (8 * n), np.pi * (1 + np.sqrt(5)) * k           # Fibonacci half sphere
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(t), r * np.sin(t), z], axis=1)


def refine(f, c):
    """Unit vector that maximises f near the direction c. The best direction is often a symmetry axis; a
    direction from the grid is slightly off, and would show too low a symmetry."""
    if len(c) == 1 or f(c) == 0:
        return c
    top = f(c)
    simplex = np.vstack([c, c + 0.02 * np.eye(len(c))])
    best = minimize(lambda x: -f(x / np.linalg.norm(x)) / top, c, method="Nelder-Mead",
                    options=dict(initial_simplex=simplex, xatol=1e-7, fatol=1e-15, maxiter=600)).x
    return best / np.linalg.norm(best)


# ──────────────────────────────────────────────────────────────────────────────
# Response to light
# ──────────────────────────────────────────────────────────────────────────────

def largest(u):
    return float(np.linalg.norm(np.reshape(u, (-1, 3)), axis=1).max())


def symmetry_after(atoms, u):
    """Space group of the structure displaced along u, whatever the size of u, and
    whether that structure is chiral."""
    if largest(u) < 1e-7:
        r = chirality_report(atoms, symprec=1e-3)
    else:
        a = atoms.copy()
        a.positions += np.reshape(u, (-1, 3)) * 0.05 / largest(u)      # enlarged, to see it clearly
        r = chirality_report(a, symprec=1e-3)
    return f"{r['sg_symbol']} ({r['sg_number']})", r["chiral"]


def respond(modes, energy_density=1e-4, pol=None, charges=None, amplitude=0.05):
    """
    Response to pumping each infrared-active set of modes. energy_density: absorbed
    energy in eV/Å³. Returns a list of dicts, one per set that the light can drive.
    """
    atoms = modes.atoms.copy()
    atoms.positions = modes.r0
    energy = energy_density * atoms.get_volume()
    parent_chiral = chirality_report(atoms)["chiral"]
    out = []
    for s, active in zip(modes.sets, modes.infrared):
        if not active:
            continue
        w2 = float(np.mean(modes.w2[s]))
        T, half = modes.coupling_tensor(s, amplitude), modes.coupling_tensor(s, amplitude / 2)

        def shift(c, tensor=T):
            return modes.displacement(np.einsum("a,b,abk->k", c, c, tensor), w2, energy)

        if pol is not None:
            c = modes.driven_direction(s, pol, charges)
            if c is None:
                continue
        else:
            def size(c, handed):
                u = shift(c / np.linalg.norm(c)).ravel()
                return largest(handed_part(u, modes.ops) if handed else u)

            trial = directions(len(s))
            total = [size(c, False) for c in trial]
            twist = [0.0 if parent_chiral else size(c, True) for c in trial]
            by_hand = max(twist) > 1e-3 * max(total)
            c = refine(lambda c: size(c, by_hand), trial[int(np.argmax(twist if by_hand else total))])
        u = shift(c)
        h = np.zeros_like(u) if parent_chiral else handed_part(u.ravel(), modes.ops).reshape(-1, 3)
        name, chiral = symmetry_after(atoms, u)
        rms_q = np.sqrt(energy / w2)
        out.append({
            "thz": float(np.mean(modes.thz[s])), "degeneracy": len(s), "set": s, "direction": c,
            "pump": largest(modes.vecs[:, s] @ c / modes.root_m) * rms_q * np.sqrt(2),
            "u": u, "shift": largest(u), "handed": largest(h), "spacegroup": name,
            "chiral": bool(chiral), "turns_chiral": bool(chiral and not parent_chiral),
            "coupling": -np.einsum("a,b,abk->k", c, c, T),
            "error": largest(shift(c, half) - u) / max(largest(u), 1e-12)})
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def plot(results, energy, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for turns, color, label in ((False, "0.55", "stays achiral, or was chiral before"), (True, "C3", "turns chiral")):
        r = [x for x in results if x["turns_chiral"] == turns]
        if r:
            ax.bar([x["thz"] for x in r], [1e3 * x["shift"] for x in r], width=0.35, color=color, label=label)
    ax.set(xlabel="Laser frequency (THz)", ylabel="Largest atomic shift (mÅ)",
           title=f"{title}, {energy:g} meV/Å³ absorbed")
    ax.set_xlim(0, 1.05 * max(x["thz"] for x in results))
    ax.legend()
    fig.tight_layout()
    fig.savefig("light.png", dpi=200)
    plt.close(fig)


def parse_charges(items, atoms):
    if items:
        table = {k: float(v) for k, v in (x.split("=") for x in items)}
        missing = set(atoms.get_chemical_symbols()) - set(table)
        if missing:
            raise ValueError(f"--charges lacks {', '.join(sorted(missing))}")
        q = np.array([table[x] for x in atoms.get_chemical_symbols()])
    else:
        q = -np.array([PAULING.get(x, 1.5) for x in atoms.get_chemical_symbols()])
    return q - q.mean()


def main():
    p = argparse.ArgumentParser(description="What a laser pulse does to a crystal: structure and symmetry while an "
                                            "infrared phonon is driven.")
    p.add_argument("--poscar", default="POSCAR", help="Crystal structure (default: POSCAR).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--energy", type=float, default=0.1, help="Absorbed energy density in meV/Å³ (default: 0.1, "
                                                              "which is 16 J/cm³).")
    p.add_argument("--pol", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="Polarization of the light, Cartesian, in the standard primitive cell that the tool "
                        "writes to light_modes/POSCAR_ground.")
    p.add_argument("--charges", nargs="+", metavar="EL=Q", help="Atomic charges for --pol, e.g. P=5 B=3 O=-2.")
    p.add_argument("--no_relax", action="store_true", help="Use the structure as given.")
    args = p.parse_args()
    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)
    if args.energy <= 0:
        p.error("--energy must be positive")
    try:
        atoms = primitive(read(args.poscar, format="vasp"))
        charges = parse_charges(args.charges, atoms)
    except ValueError as err:
        print(f"Error: {err}"); sys.exit(1)
    pol = None
    if args.pol:
        if not np.any(args.pol):
            p.error("--pol cannot be zero")
        pol = np.array(args.pol) / np.linalg.norm(args.pol)

    calc = load_calculator(args.model)
    ok = True
    if not args.no_relax:
        atoms, ok = relax(atoms, calc)
    parent = chirality_report(atoms)
    modes = GammaModes(atoms, calc)
    lines = [f"{atoms.get_chemical_formula()}, {parent['sg_symbol']} ({parent['sg_number']}), "
             f"{'chiral' if parent['chiral'] else 'not chiral'}; model {args.model}",
             f"Absorbed energy: {args.energy:g} meV/Å³ ({args.energy * 160.2:.3g} J/cm³). Shifts grow in proportion to it."]
    if not ok:
        lines.append("WARNING: the relaxation did not converge")
    if len(modes.thz) and modes.thz[0] < 0.3:
        print("\n".join(lines))
        print(f"Error: the lowest optical mode at Γ is at {modes.thz[0]:.2f} THz. The structure is unstable, or "
              "nearly, in this model, and a response to light has no meaning."); sys.exit(1)
    results = respond(modes, args.energy * 1e-3, pol, charges)
    if not results:
        print("\n".join(lines))
        print("No infrared-active mode" + (" for this polarization." if args.pol else ": light cannot drive this crystal."))
        sys.exit(0)

    os.makedirs("light_modes", exist_ok=True)
    write("light_modes/POSCAR_ground", atoms, format="vasp", direct=True)
    lines += ["", " pump THz   cm⁻¹   deg   pump motion Å   shift mÅ   handed mÅ   under light"]
    for i, r in enumerate(results, 1):
        a = atoms.copy()
        a.positions += r["u"]
        write(f"light_modes/POSCAR_{i:02d}_{r['thz']:.1f}THz", a, format="vasp", direct=True)
        lines.append(f"{r['thz']:9.2f} {r['thz'] * THZ_TO_CM:6.0f} {r['degeneracy']:5d} {r['pump']:12.3f} "
                     f"{1e3 * r['shift']:12.2f} {1e3 * r['handed']:11.2f}   {r['spacegroup']}"
                     + ("  <- turns chiral" if r["turns_chiral"] else ""))
    lines.append("")
    best = max(results, key=lambda r: r["handed"])
    turned = [r for r in results if r["turns_chiral"]]
    if best["turns_chiral"] and best["handed"] > 1e-6:
        lines.append(f"Light at {best['thz']:.1f} THz makes this crystal chiral. The strongest handed shift is "
                     f"{1e3 * best['handed']:.2f} mÅ. A mirror-related polarization gives the other hand.")
    elif turned:
        lines.append("Some modes lead to a chiral space group, but without a net handed shift at this order.")
    elif parent["chiral"]:
        lines.append("The crystal is chiral already; the table shows how light changes its symmetry.")
    elif any(round(np.linalg.det(R)) == -1 and np.allclose(R, -np.eye(3)) for R, _ in modes.ops):
        lines.append("The crystal has inversion symmetry, which this mechanism cannot break: it stays achiral.")
    else:
        lines.append("Light does not make this crystal chiral through a single mode.")
    if pol is not None and not args.charges and any(not modes.direction_is_fixed(r["set"]) for r in results):
        lines.append("WARNING: in this crystal class the driven direction depends on the atomic charges, which are "
                     "estimated here; give --charges")
    for r in results:
        soft = modes.thz[int(np.argmax(np.abs(r["coupling"] / modes.w2)))]
        if soft < 1.5:
            lines.append(f"WARNING: the response to {r['thz']:.1f} THz comes from a soft mode at {soft:.2f} THz; "
                         "check that mode with DFT")
        if r["error"] > 0.1 and r["shift"] > 0.05 * max(x["shift"] for x in results):
            lines.append(f"WARNING: the response to {r['thz']:.1f} THz changes by {100 * r['error']:.0f} % with the "
                         "displacement used to compute it: higher-order terms matter")
        if r["pump"] > 0.3:
            lines.append(f"WARNING: at this energy the {r['thz']:.1f} THz mode moves atoms by {r['pump']:.2f} Å, too "
                         "far for this theory; lower --energy")

    with open("light.dat", "w", encoding="utf-8") as f:
        f.write("# pump_THz  degeneracy  pump_motion_A  shift_A  handed_shift_A  turns_chiral  spacegroup\n")
        for r in results:
            f.write(f"{r['thz']:9.4f} {r['degeneracy']:3d} {r['pump']:10.5f} {r['shift']:12.6f} {r['handed']:12.6f} "
                    f"{int(r['turns_chiral'])}  {r['spacegroup'].replace(' ', '')}\n")
    with open("light_couplings.dat", "w", encoding="utf-8") as f:
        f.write("# V = g Q_pump^2 Q_k ; g in meV/(A sqrt(amu))^3 ; the sign of g depends on the sign chosen for mode k\n"
                "# pump_THz  mode_THz  g\n")
        for r in results:
            for nu, g in zip(modes.thz, r["coupling"]):
                f.write(f"{r['thz']:9.4f} {nu:9.4f} {1e3 * g:12.3f}\n")
    text = "\n".join(lines)
    with open("light_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    plot(results, args.energy, atoms.get_chemical_formula())
    print("\n" + text)
    print("\nWritten: light.dat, light_couplings.dat, light_summary.txt, light.png, light_modes/")


if __name__ == "__main__":
    main()
