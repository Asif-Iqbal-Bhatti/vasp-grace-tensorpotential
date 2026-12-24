#!/usr/bin/env python3
"""
distinguish.py

Which measurement tells my candidate structures apart? Give two or more structures of
the same material; the tool predicts what common experiments would show for each one
and ranks the experiments by how clearly they separate the candidates.

What it compares
----------------
    exact, from symmetry alone
        second-harmonic generation / piezoelectricity, pyroelectricity, optical activity,
        birefringence (dark between crossed polarizers or not), number of Raman and
        infrared lines
    predicted with the GRACE model
        powder diffraction, Raman and infrared line positions, density, bulk modulus

A marker is a peak or line that one candidate has and the other has nowhere near. Its
separation is the distance to the nearest peak of the other candidate, divided by the
expected error of both predictions and of the instrument:
    above 2    clear        1 to 2    risky        below 1    do not rely on it

Usage
-----
    grace-distinguish --poscars rutile.vasp anatase.vasp brookite.vasp
    grace-distinguish --poscars A.vasp B.vasp --length_error 0.5 --frequency_error 4
    grace-distinguish --poscars A.vasp B.vasp --wavelength 0.7093         # Mo instead of Cu

Outputs
-------
    distinguish_summary.txt    the ranking for every pair, and the fewest measurements that do it all
    distinguish.dat            every diffraction peak and every Raman or infrared line
    distinguish.png            diffraction patterns and Raman lines on top of each other

Limits: Raman and infrared intensities are not predicted, so an allowed line can be too
weak to see. Seeing a marker rules out the other candidate; not seeing it proves little.
Diffraction intensities use Thomas-Fermi form factors, no thermal motion and no texture:
good enough to tell strong from weak. The splitting of polar vibrations into transverse
and longitudinal ones is missing (transverse frequencies are given). Electronic properties
are unknown to the model: infrared lines and second-harmonic light need an insulator.
Mirror images give the same result in every test here.

The default error of 8 % for frequencies is what GRACE-2L-OAM shows for the Raman lines of
rutile, anatase, zinc blende and calcite, where nearly all predictions are too low.
"""

import os
import sys
import argparse
import itertools
import numpy as np
from ase.io import read

try:
    from .calculator import load_calculator, DEFAULT_MODEL
    from .condmat.light import GammaModes, primitive, relax, THZ_TO_CM
    from .condmat.chirality import chirality_report
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator, DEFAULT_MODEL
    from vasp_grace.condmat.light import GammaModes, primitive, relax, THZ_TO_CM
    from vasp_grace.condmat.chirality import chirality_report

EV_A3_TO_GPA = 160.21766
AMU_A3_TO_G_CM3 = 1.66053907
SOFT_ERROR = 100.0      # cm⁻¹; error of soft vibrations, sqrt(error of frequency²)


# ──────────────────────────────────────────────────────────────────────────────
# Symmetry: what a crystal can show at all
# ──────────────────────────────────────────────────────────────────────────────

def characters(R):
    """Traces of a rotation acting on a vector, a symmetric tensor, a third-rank tensor
    that is symmetric in two indices, and an axial symmetric tensor."""
    v = np.trace(R)
    s = 0.5 * (v**2 + np.trace(R @ R))
    return dict(vector=v, tensor=s, third=v * s, gyration=np.linalg.det(R) * s)


def independent(ops, kind):
    """Number of independent components that the point group leaves in a tensor."""
    return int(round(np.mean([characters(R)[kind] for R, _ in ops])))


def symmetry_tests(ops):
    return {"second-harmonic light, piezoelectricity": independent(ops, "third") > 0,
            "pyroelectricity": independent(ops, "vector") > 0,
            "optical activity": independent(ops, "gyration") > 0,
            "bright between crossed polarizers": independent(ops, "tensor") > 1}


def lines(modes):
    """Frequencies (cm⁻¹) of the Raman-active and infrared-active vibrations."""
    out = dict(Raman=[], infrared=[])
    for s, ir in zip(modes.sets, modes.infrared):
        e, nu = modes.vecs[:, s], float(np.mean(modes.thz[s])) * THZ_TO_CM
        raman = sum(np.trace(e.T @ D @ e) * characters(R)["tensor"] for R, D in modes.ops) / len(modes.ops) > 0.5
        if raman:
            out["Raman"].append(nu)
        if ir:
            out["infrared"].append(nu)
    return {k: np.array(sorted(v)) for k, v in out.items()}


# ──────────────────────────────────────────────────────────────────────────────
# Powder diffraction
# ──────────────────────────────────────────────────────────────────────────────

def form_factor(Z, q):
    """X-ray form factor of an atom in the Thomas-Fermi model (Molière's fit); q in 1/Å."""
    a = 0.8853 * 0.529177 * Z ** (-1 / 3)
    return Z * sum(al * be**2 / (be**2 + (q * a) ** 2) for al, be in ((0.10, 6.0), (0.55, 1.2), (0.35, 0.3)))


def powder(atoms, wavelength=1.5406, limit=90.0, merge=0.02):
    """Peaks as (2θ in degrees, intensity with the strongest = 100)."""
    rec = atoms.cell.reciprocal().array                                  # rows, without 2π
    smax = 2 * np.sin(np.radians(limit / 2)) / wavelength
    n = [int(smax * np.linalg.norm(a)) + 1 for a in atoms.cell.array]
    hkl = np.array(list(itertools.product(*[range(-m, m + 1) for m in n])))
    s = np.linalg.norm(hkl @ rec, axis=1)
    keep = (s > 1e-6) & (s < smax)
    hkl, s = hkl[keep], s[keep]
    f = np.array([form_factor(Z, 2 * np.pi * s) for Z in atoms.numbers])
    F = (f * np.exp(2j * np.pi * atoms.get_scaled_positions() @ hkl.T)).sum(axis=0)
    th = np.arcsin(s * wavelength / 2)
    I = np.abs(F) ** 2 * (1 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * np.cos(th))
    order = np.argsort(th)
    x, I = np.degrees(2 * th[order]), I[order]
    groups = np.split(np.arange(len(x)), np.flatnonzero(np.diff(x) > merge) + 1)
    peaks = np.array([(np.average(x[g], weights=I[g] + 1e-12), I[g].sum()) for g in groups])
    peaks[:, 1] *= 100 / peaks[:, 1].max()
    return peaks[peaks[:, 1] > 0.1]


# ──────────────────────────────────────────────────────────────────────────────
# One candidate, and the comparison of two
# ──────────────────────────────────────────────────────────────────────────────

def bulk_modulus(atoms, calc, strain=0.01):
    """GPa, from the pressure at ± strain of the lengths, atoms relaxed in each cell."""
    from ase.optimize import BFGS
    p, V = [], []
    for e in (-strain, strain):
        a = atoms.copy()
        a.set_cell(a.cell * (1 + e), scale_atoms=True)
        a.calc = calc
        BFGS(a, logfile=None).run(fmax=5e-3, steps=200)
        p.append(-np.trace(a.get_stress(voigt=False)) / 3)
        V.append(a.get_volume())
    return -atoms.get_volume() * (p[1] - p[0]) / (V[1] - V[0]) * EV_A3_TO_GPA


def predict(atoms, calc, name="", wavelength=1.5406, do_relax=True):
    start = primitive(atoms)
    d = start.get_all_distances(mic=True) + 9 * np.eye(len(start))
    if d.min() < 0.6:
        raise ValueError(f"two atoms are only {d.min():.2f} Å apart; check the structure")
    atoms, ok = relax(start, calc) if do_relax else (start, True)
    change = atoms.get_volume() / start.get_volume() - 1
    if abs(change) > 0.3 or not np.isfinite(change):
        raise ValueError(f"the volume changed by {100 * change:+.0f} % in the relaxation; check the structure")
    atoms.calc = calc
    energy, modes, sg = atoms.get_potential_energy() / len(atoms), GammaModes(atoms, calc), chirality_report(atoms)
    return dict(name=name, atoms=atoms, converged=ok, energy=energy, group=f"{sg['sg_symbol']} ({sg['sg_number']})",
                formula=atoms.get_chemical_formula(mode="metal", empirical=True), symmetry=symmetry_tests(modes.ops), lines=lines(modes),
                unstable=float(modes.thz.min()) if modes.thz.min() < -0.1 else 0.0, xrd=powder(atoms, wavelength),
                density=atoms.get_masses().sum() / atoms.get_volume() * AMU_A3_TO_G_CM3, modulus=bulk_modulus(atoms, calc))


def best_marker(mine, other, error, strong=None):
    """The entry of `mine` that is furthest from every entry of `other`, in units of the error there."""
    if len(mine) == 0:
        return None
    gap = np.abs(mine[:, None] - other[None]).min(axis=1) if len(other) else np.full(len(mine), np.inf)
    score = gap / error(mine)
    if strong is not None:
        score = np.where(strong, score, 0)
    k = int(np.argmax(score))
    return float(mine[k]), float(min(score[k], 99))


def compare(a, b, length_error=1.0, frequency_error=8.0, modulus_error=10.0):
    """
    Every test that could separate a from b: dicts with kind, separation (None for exact
    yes/no tests) and what to look for. Errors in percent; for two predictions they add
    in quadrature.
    """
    out, two = [], np.sqrt(2)
    for test in a["symmetry"]:
        if a["symmetry"][test] != b["symmetry"][test]:
            yes, no = (a, b) if a["symmetry"][test] else (b, a)
            out.append(dict(kind=test, separation=None, text=f"allowed in {yes['name']}, forbidden in {no['name']}"))
    for kind in ("Raman", "infrared"):
        na, nb = len(a["lines"][kind]), len(b["lines"][kind])
        if na != nb:
            most, few = (a, b) if na > nb else (b, a)
            out.append(dict(kind=f"number of {kind} lines", separation=None,
                            text=f"{len(most['lines'][kind])} allowed in {most['name']}, {len(few['lines'][kind])} in {few['name']}: "
                                 f"more than {len(few['lines'][kind])} lines rule out {few['name']}"))
    def angle_error(x):
        return two * 2 * np.degrees(np.tan(np.radians(x / 2))) * length_error / 100 + 0.1
    def line_error(x):
        # soft vibrations: the error is constant in the squared frequency, so it grows as 1/x
        return two * np.hypot(x * frequency_error / 100, SOFT_ERROR**2 / (2 * x)) + 2
    for p, q in ((a, b), (b, a)):
        m = best_marker(p["xrd"][:, 0], q["xrd"][q["xrd"][:, 1] > 2][:, 0], angle_error, strong=p["xrd"][:, 1] >= 20)
        if m and m[1] < 1:
            out.append(dict(kind="powder diffraction", separation=m[1], text="every strong peak of one has a peak of the other nearby"))
        elif m:
            size = p["xrd"][np.argmin(np.abs(p["xrd"][:, 0] - m[0])), 1]
            out.append(dict(kind="powder diffraction", separation=m[1], position=m[0], owner=p["name"],
                            text=f"peak at 2θ = {m[0]:.1f}° (intensity {size:.0f}) in {p['name']}, none near in {q['name']}"))
        for kind in ("Raman", "infrared"):
            x, y = p["lines"][kind], q["lines"][kind]
            m = best_marker(x[x > 30], y, line_error)
            if m and m[1] < 1:
                out.append(dict(kind=kind, separation=m[1], text="every line of one has a line of the other nearby"))
            elif m:
                out.append(dict(kind=kind, separation=m[1], position=m[0], owner=p["name"],
                                text=f"line at {m[0]:.0f} cm⁻¹ allowed in {p['name']}, none near in {q['name']}"))
    for kind, key, err, unit in (("density", "density", 3 * length_error, "g/cm³"), ("bulk modulus", "modulus", modulus_error, "GPa")):
        x, y = a[key], b[key]
        out.append(dict(kind=kind, separation=abs(x - y) / (np.hypot(x, y) * err / 100),
                        text=f"{x:.4g} {unit} in {a['name']}, {y:.4g} in {b['name']}"))
    best = {}                                                     # the better marker of each kind
    for t in out:
        s = t["separation"]
        if t["kind"] not in best or s is not None and s > best[t["kind"]]["separation"]:
            best[t["kind"]] = t
    return sorted(best.values(), key=lambda t: (t["separation"] is None, -(t["separation"] or 0)))


EASY = ["powder diffraction", "Raman", "density", "infrared", "bright between crossed polarizers",
        "second-harmonic light, piezoelectricity", "bulk modulus", "optical activity", "pyroelectricity"]


def fewest(pairs, clear=2.0):
    """Smallest set of measurement kinds that separates every pair clearly; ties go to the
    easier experiment. Returns (kinds, pairs that nothing separates)."""
    works = {k: {p for p, tests in pairs.items() for t in tests
                 if t["kind"] == k and (t["separation"] is None or t["separation"] >= clear)} for k in EASY}
    possible = set().union(*works.values())
    for n in range(1, len(EASY) + 1):
        for c in itertools.combinations(EASY, n):
            if possible and set().union(*(works[k] for k in c)) == possible:
                return list(c), set(pairs) - possible
    return [], set(pairs) - possible


def plot(found, pairs, filename="distinguish.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(found), 2, figsize=(11, 1.5 * len(found) + 1), sharex="col", squeeze=False)
    colors = ["#2a6fbb", "#c4572e", "#3f8f5a", "#7a5ab5", "#8a6d1f", "#555555"]
    marks = [t for tests in pairs.values() for t in tests if t.get("position") and t["separation"] >= 2]
    for k, (f, (ax, bx)) in enumerate(zip(found, axes)):
        c = colors[k % len(colors)]
        ax.vlines(f["xrd"][:, 0], 0, f["xrd"][:, 1], color=c, lw=1.4)
        bx.vlines(f["lines"]["Raman"], 0, 1, color=c, lw=1.4)
        for t in marks:
            if t["owner"] == f["name"] and t["kind"] == "powder diffraction":
                ax.plot(t["position"], 112, "v", color="k", ms=6)
            if t["owner"] == f["name"] and t["kind"] == "Raman":
                bx.plot(t["position"], 1.12, "v", color="k", ms=6)
        ax.set(ylim=(0, 125), yticks=[]); bx.set(ylim=(0, 1.25), yticks=[])
        ax.set_ylabel(f["name"], rotation=0, ha="right", va="center")
        for x in (ax, bx):
            x.spines[["top", "right", "left"]].set_visible(False)
    axes[0, 0].set_title("Powder diffraction", fontsize=11); axes[0, 1].set_title("Raman lines allowed by symmetry", fontsize=11)
    axes[-1, 0].set_xlabel("2θ (degrees)"); axes[-1, 1].set_xlabel("Raman shift (cm⁻¹)"); axes[-1, 1].set_xlim(left=0)
    fig.text(0.99, 0.01, "▼ marker: the candidate it separates has nothing near", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(filename, dpi=200); plt.close(fig)


def report(found, pairs):
    out = []
    low = min(f["energy"] for f in found)
    same = len({f["formula"] for f in found}) == 1
    if not same:
        out.append("WARNING: the candidates have different compositions; energies are not compared")
    w = max(len(f["name"]) for f in found)
    for f in found:
        extra = f"  {1e3 * (f['energy'] - low):6.1f} meV/atom above the lowest" if same else ""
        out.append(f"{f['name']:{w}s}  {f['formula']}, {f['group']}, {f['density']:.3f} g/cm³, Raman lines {len(f['lines']['Raman'])}, "
                   f"infrared {len(f['lines']['infrared'])}{extra}")
        if f["unstable"]:
            out.append(f"WARNING: {f['name']} has an unstable vibration at Γ in this model ({f['unstable']:.2f} THz): either the crystal "
                       "distorts, or the model is wrong for this soft vibration; do not rely on its low-frequency lines")
        if not f["converged"]:
            out.append(f"WARNING: the relaxation of {f['name']} did not converge")
    for (a, b), tests in pairs.items():
        out += ["", f"{a} or {b}?"]
        for t in tests:
            s = t["separation"]
            level = "yes/no" if s is None else "clear" if s >= 2 else "risky" if s >= 1 else "no use"
            number = "      " if s is None else f"{s:6.1f}"
            out.append(f"  {level:7s}{number}  {t['kind']}: {t['text']}")
        if all(t["separation"] is not None and t["separation"] < 0.1 for t in tests):
            out.append("  Nothing here separates them: they are the same crystal or mirror images. Mirror images differ only in the\n"
                       "  sign of optical rotation, in circular dichroism, and in anomalous X-ray scattering of a single crystal.")
    kinds, left = fewest(pairs)
    out += ["", "Fewest measurements that separate all candidates: " + (" + ".join(kinds) if kinds else "none of these is clear enough")]
    if left and kinds:
        out.append("Not separated clearly by any test: " + "; ".join(f"{a} and {b}" for a, b in sorted(left)))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description="Which measurement tells my candidate structures apart, and where to look?")
    p.add_argument("--poscars", nargs="+", required=True, help="Two or more candidate structures (POSCAR format).")
    p.add_argument("--names", nargs="+", help="Names for the report (default: file names).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--wavelength", type=float, default=1.5406, help="X-ray wavelength in Å (default: 1.5406, Cu Kα1).")
    p.add_argument("--length_error", type=float, default=1.0, help="Expected error of lattice constants, %% (default: 1).")
    p.add_argument("--frequency_error", type=float, default=8.0, help="Expected error of vibration frequencies, %% (default: 8).")
    p.add_argument("--modulus_error", type=float, default=10.0, help="Expected error of the bulk modulus, %% (default: 10).")
    p.add_argument("--max_atoms", type=int, default=60, help="Refuse larger primitive cells (default: 60).")
    p.add_argument("--no_relax", action="store_true", help="Use the structures as given.")
    args = p.parse_args()
    if len(args.poscars) < 2:
        p.error("--poscars needs at least two structures")
    if min(args.wavelength, args.length_error, args.frequency_error, args.modulus_error) <= 0:
        p.error("--wavelength and the errors must be positive")
    names = args.names or [os.path.splitext(os.path.basename(x))[0] for x in args.poscars]
    if len(names) != len(args.poscars) or len(set(names)) != len(names):
        if args.names:
            p.error("--names needs one different name for every structure")
        names = list(args.poscars)
        if len(set(names)) != len(names):
            p.error("a structure is given twice")
    atoms = []
    for path in args.poscars:
        if not os.path.exists(path):
            print(f"Error: {path} not found."); sys.exit(1)
        try:
            a = primitive(read(path, format="vasp"))
        except ValueError as err:
            print(f"Error: {path}: {err}"); sys.exit(1)
        if len(a) > args.max_atoms:
            print(f"Error: {path}: the primitive cell has {len(a)} atoms (--max_atoms {args.max_atoms})."); sys.exit(1)
        atoms.append(a)
    calc, found = load_calculator(args.model), []
    for name, a in zip(names, atoms):
        print(f"{name}: {len(a)} atoms", flush=True)
        try:
            found.append(predict(a, calc, name, args.wavelength, not args.no_relax))
        except ValueError as err:
            print(f"Error: {name}: {err}"); sys.exit(1)
    pairs = {(a["name"], b["name"]): compare(a, b, args.length_error, args.frequency_error, args.modulus_error)
             for a, b in itertools.combinations(found, 2)}
    text = (f"Model {args.model}; expected errors: lattice constants {args.length_error:g} %, frequencies {args.frequency_error:g} %, "
            f"bulk modulus {args.modulus_error:g} %\nSeparation in units of the expected error: above 2 clear, 1 to 2 risky, below 1 no use\n\n" + report(found, pairs))
    with open("distinguish_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open("distinguish.dat", "w", encoding="utf-8") as f:
        f.write("# structure  kind  position (2theta in degrees, or cm-1)  intensity (diffraction only)\n")
        for c in found:
            name = c["name"].replace(" ", "_")
            f.writelines(f"{name} diffraction {x:9.3f} {i:7.2f}\n" for x, i in c["xrd"])
            f.writelines(f"{name} {k} {x:9.2f} -\n" for k in ("Raman", "infrared") for x in c["lines"][k])
    plot(found, pairs)
    print("\n" + text + "\n\nWritten: distinguish_summary.txt, distinguish.dat, distinguish.png")


if __name__ == "__main__":
    main()
