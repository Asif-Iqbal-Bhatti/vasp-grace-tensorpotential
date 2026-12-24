#!/usr/bin/env python3
"""
calibrate.py

Teach a GRACE model from measured numbers, without DFT. Give crystals with measured
lattice constants and a few measured Raman or infrared lines; the tool finds the smallest
correction of the model that reproduces them, and saves it for every other tool.

Method
------
    E = (1 + a) E_GRACE + 1/2 sum_ij g(r_ij)

a removes the general softness of universal potentials. g is a smooth, short pair function
for each pair of elements. At the measured structure of each crystal

    - the stress and the forces must vanish,
    - the vibrations at Γ must have the measured frequencies.

All of these are linear in a and g once GRACE has been evaluated, so each crystal costs one
phonon calculation at Γ and the rest is linear algebra. The correction is the Bayesian
estimate with a prior that prefers no correction; its strength and smoothness are chosen by
the evidence of the data. This also gives error bars, and the error for every line when that line
is left out of the fit: the honest measure of what the correction is worth.

Measured data, a text file with one block per crystal (structure file = measured structure)
-----------------------------------------------------------------------------------------
    rutile.vasp
        raman     143 447 612 826
        infrared  189 388 500
    calcite.vasp
        raman     156 282 712 1086 1435

Frequencies in cm⁻¹; for polar vibrations the transverse ones. Lines that are allowed but
were not seen can be left out. The tool prints which line it gave to which vibration.

Usage
-----
    grace-calibrate --measured data.txt                          # writes calibration.json
    grace-calibrate --measured data.txt --test other.txt         # crystals it has not seen
    grace-calibrate --measured data.txt --predict new.vasp       # lines of a new crystal, with error bars
    grace-light --model GRACE-3L-OMAT-large+calibration.json     # use it in any vasp-grace tool

Outputs
-------
    calibration.json, calibrate_summary.txt, calibrate.dat, calibrate.png

Limits: measurements at room temperature go into the potential, so a simulation at finite
temperature adds thermal expansion and softening a second time. Pairs of elements that are not
in the data get only the factor 1 + a. Energies of different compositions must not be compared
with a corrected model. Check the assignment of the lines when vibrations lie close together.

References: B. Deng et al., npj Comput. Mater. 11, 9 (2025) (softness of universal potentials);
C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning (2006), sec. 5.4
(evidence and leave-one-out errors).
"""

import os
import sys
import copy
import json
import argparse
import itertools
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read
from ase.neighborlist import neighbor_list

try:
    from .calculator import load_calculator
    from .condmat.light import GammaModes, primitive, relax, SQRT_TO_THZ, THZ_TO_CM
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator
    from vasp_grace.condmat.light import GammaModes, primitive, relax, SQRT_TO_THZ, THZ_TO_CM

MODEL = "GRACE-3L-OMAT-large"
CUTOFF, WIDTH = 5.0, 0.4                                  # Å
CENTERS = np.arange(1.0, CUTOFF, 0.3)
GPA = 1 / 160.21766
STRESS_ERROR, FORCE_ERROR = 0.2 * GPA, 0.02               # eV/Å³, eV/Å
SCALE_PRIOR = 0.2


# ──────────────────────────────────────────────────────────────────────────────
# The correction, and the calculator that carries it
# ──────────────────────────────────────────────────────────────────────────────

def basis(r):
    """Values, first and second derivatives of the pair functions, each (len(r), functions)."""
    x = (r[:, None] - CENTERS) / WIDTH
    g = np.exp(-0.5 * x**2); g1 = -x / WIDTH * g; g2 = (x**2 - 1) / WIDTH**2 * g
    u = np.clip(1 - (r / CUTOFF) ** 2, 0, None)[:, None]; r = r[:, None]
    f, f1, f2 = u**3, -6 * r / CUTOFF**2 * u**2, -6 / CUTOFF**2 * u**2 + 24 * r**2 / CUTOFF**4 * u
    return g * f, g1 * f + g * f1, g2 * f + 2 * g1 * f1 + g * f2


def pair_name(a, b):
    return "-".join(sorted((a, b)))


class CorrectedCalculator(Calculator):
    """GRACE with a calibration: (1 + a) E_GRACE + pair functions."""
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, base, scale, pairs):
        super().__init__()
        self.base, self.scale, self.pairs = base, float(scale), {k: np.asarray(v, float) for k, v in pairs.items()}

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms.copy(); a.calc = self.base; s = 1 + self.scale
        E, F = a.get_potential_energy(), a.get_forces()
        extra = {k: v for k, v in self.base.results.items() if k not in self.implemented_properties}
        i, j, r, D = neighbor_list("ijdD", a, CUTOFF)
        e, slope = np.zeros(len(r)), np.zeros(len(r))
        names = np.array(a.get_chemical_symbols())
        B, B1, _ = basis(r)
        for pair, c in self.pairs.items():
            x, y = pair.split("-")
            k = ((names[i] == x) & (names[j] == y)) | ((names[i] == y) & (names[j] == x))
            e[k], slope[k] = B[k] @ c, B1[k] @ c
        f = (slope / r)[:, None] * D                       # force on atom i
        dF = np.zeros((len(a), 3)); np.add.at(dF, i, f)
        dE = np.bincount(i, 0.5 * e, len(a))
        self.results = dict(extra, energy=s * E + dE.sum(), free_energy=s * E + dE.sum(), forces=s * F + dF)
        if "energies" in self.base.results:
            self.results["energies"] = s * np.ravel(self.base.results["energies"]) + dE
        if a.cell.rank == 3:
            w = 0.5 * np.einsum("n,na,nb->ab", slope / r, D, D) / a.get_volume()
            self.results["stress"] = s * a.get_stress() + w[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]


def load_calibration(path, base, model=None):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if model is not None and d["model"] != model:
        raise ValueError(f"{path} was made for the model {d['model']}, not for {model}")
    if not np.allclose(d["centers"], CENTERS) or d["cutoff"] != CUTOFF or d["width"] != WIDTH:
        raise ValueError(f"{path} was written by a different version of grace-calibrate")
    return CorrectedCalculator(base, d["scale"], d["pairs"])


# ──────────────────────────────────────────────────────────────────────────────
# One crystal: what GRACE says, and how every parameter changes it
# ──────────────────────────────────────────────────────────────────────────────

class Crystal:
    """
    Stress, forces and vibrations at one fixed structure as linear functions of the
    parameters theta = (a, coefficients of the pair functions).
    """

    def __init__(self, atoms, calc, pairs, name="", raman=(), infrared=()):
        self.name, self.seen = name, dict(Raman=np.sort(np.asarray(raman, float)), infrared=np.sort(np.asarray(infrared, float)))
        self.atoms = a = primitive(atoms)
        a.calc = calc
        s = a.get_stress(); f = a.get_forces().ravel()
        self.modes = GammaModes(a, calc)
        n, m = len(a), len(CENTERS)
        self.size = 1 + m * len(pairs)
        self.stress0, self.force0 = s, f
        dS, dF, dH = np.zeros((6, self.size)), np.zeros((3 * n, self.size)), np.zeros((self.size, 3 * n, 3 * n))
        i, j, r, D = neighbor_list("ijdD", a, CUTOFF)
        _, B1, B2 = basis(r); names = a.get_chemical_symbols(); u = D / r[:, None]
        which = np.array([pairs.index(pair_name(names[x], names[y])) if pair_name(names[x], names[y]) in pairs else -1 for x, y in zip(i, j)])
        uu = u[:, :, None] * u[:, None]
        for q in range(len(pairs)):
            k = which == q
            for t in range(m):
                c = 1 + q * m + t
                w = 0.5 * np.einsum("n,na,nb->ab", B1[k, t] * r[k], u[k], u[k]) / a.get_volume()
                dS[:, c] = w[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                force = np.zeros((n, 3)); np.add.at(force, i[k], B1[k, t, None] * u[k]); dF[:, c] = force.ravel()
                block = B2[k, t, None, None] * uu[k] + (B1[k, t] / r[k])[:, None, None] * (np.eye(3) - uu[k])
                H = np.zeros((n, n, 3, 3)); np.add.at(H, (i[k], i[k]), block); np.add.at(H, (i[k], j[k]), -block)
                dH[c] = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        dS[:, 0], dF[:, 0] = s, f
        V = self.modes.vecs / self.modes.root_m[:, None]                  # in the basis of the GRACE modes
        self.D0 = np.diag(self.modes.w2)
        self.dD = np.einsum("ax,cab,by->cxy", V, dH, V, optimize=True); self.dD[0] = self.D0
        self.dS, self.dF = dS, dF

    def vibrations(self, theta):
        """Modes with the correction: {kind: [(cm⁻¹, row of d(ω²)/d(theta), ω² of GRACE alone)]}."""
        m = copy.copy(self.modes)
        w2, U = np.linalg.eigh(self.D0 + np.tensordot(theta, self.dD, 1))
        base = self.modes.vecs
        m.w2, m.vecs = w2, base @ U
        m.thz = np.sign(w2) * np.sqrt(np.abs(w2)) * SQRT_TO_THZ
        out = dict(Raman=[], infrared=[])
        for s in m.split(1e-3):
            v = m.vecs[:, s]; c = base.T @ v
            chars = [(np.trace(v.T @ D @ v), np.trace(R), 0.5 * (np.trace(R) ** 2 + np.trace(R @ R))) for R, D in m.ops]
            row = np.einsum("xs,cxy,ys->c", c, self.dD, c, optimize=True) / len(s)
            here = np.einsum("xs,xy,ys->", c, self.D0, c) / len(s)
            line = (to_cm(here + row @ theta), row, here)
            if np.mean([x * t for x, _, t in chars]) > 0.5:
                out["Raman"].append(line)
            if np.mean([x * r for x, r, _ in chars]) > 0.5:
                out["infrared"].append(line)
        return {k: sorted(v, key=lambda x: x[0]) for k, v in out.items()}


def to_cm(w2):
    return float(np.sign(w2) * np.sqrt(abs(w2)) * SQRT_TO_THZ * THZ_TO_CM)


def from_cm(cm):
    return np.sign(cm) * (cm / THZ_TO_CM / SQRT_TO_THZ) ** 2


def assign(predicted, measured):
    """For each measured line the index of its vibration: in order, with the smallest total distance."""
    p, m = np.asarray(predicted, float), np.asarray(measured, float)
    if len(m) > len(p):
        raise ValueError(f"{len(m)} lines measured, but symmetry allows only {len(p)}")
    if len(m) == 0:
        return []
    cost = np.full((len(m) + 1, len(p) + 1), np.inf); cost[0] = 0
    for a in range(1, len(m) + 1):
        for b in range(a, len(p) + 1):
            cost[a, b] = min(cost[a, b - 1], cost[a - 1, b - 1] + abs(p[b - 1] - m[a - 1]))
    out, b = [], len(p)
    for a in range(len(m), 0, -1):
        while cost[a, b - 1] == cost[a, b]:
            b -= 1
        out.append(b - 1); b -= 1
    return out[::-1]


# ──────────────────────────────────────────────────────────────────────────────
# The fit
# ──────────────────────────────────────────────────────────────────────────────

def equations(crystals, theta, line_error, first=False):
    """Rows A, targets y (both in units of the error) and labels, with the vibrations taken at theta."""
    A, y, label = [], [], []
    for c in crystals:
        A += [*(c.dS / STRESS_ERROR), *(c.dF / FORCE_ERROR)]
        y += [*(-c.stress0 / STRESS_ERROR), *(-c.force0 / FORCE_ERROR)]; label += [None] * (6 + len(c.force0))
        vib = c.vibrations(theta)
        for kind, seen in c.seen.items():
            if len(seen) == 0:
                continue
            p = np.array([x[0] for x in vib[kind]])
            stretch = 1.0
            if first:                                                      # allow for a general softness in the first assignment
                stretch = min(np.arange(0.9, 1.3, 0.02), key=lambda s: sum(abs(p[k] * s - m) for k, m in zip(assign(p * s, seen), seen)))
            for m, k in zip(seen, assign(p * stretch, seen)):
                cm, row, here = vib[kind][k]
                err = 2 * from_cm(m) / m * np.hypot(line_error / 100 * m, 3.0)
                A.append(row / err); y.append((from_cm(m) - here) / err); label.append((c, kind, m, k, err))
    return np.array(A), np.array(y), label


def prior(pairs, strength, smooth):
    """
    Covariance of the parameters. The pair functions fade with distance like bonds do, and
    keep their shape over the length `smooth` (Å). A smooth function can change the size of a
    crystal with little effect on its vibrations; a rough one changes both.
    """
    fade = np.minimum((2.0 / CENTERS) ** 4, 4.0) * strength
    one = fade[:, None] * fade * np.exp(-0.5 * ((CENTERS[:, None] - CENTERS) / smooth) ** 2)
    P = np.kron(np.eye(len(pairs) + 1), one)[len(CENTERS) - 1:, len(CENTERS) - 1:]
    P[0], P[:, 0] = 0, 0
    P[0, 0] = SCALE_PRIOR**2
    return P


def estimate(A, y, P):
    """Posterior mean, posterior covariance, log evidence, leave-one-out residuals."""
    AP = A @ P
    K = AP @ A.T + np.eye(len(y))
    inv = np.linalg.inv(K); alpha = inv @ y
    return AP.T @ alpha, P - AP.T @ inv @ AP, -0.5 * y @ alpha - 0.5 * np.linalg.slogdet(K)[1], alpha / np.diag(inv)


def fit(crystals, pairs, line_error=1.0, strengths=np.geomspace(0.003, 10, 12), lengths=(0.2, 0.5, 1.0, 2.0), steps=60):
    choices = [(s, w, prior(pairs, s, w)) for s in strengths for w in lengths]
    theta, last = np.zeros(crystals[0].size), None
    for it in range(steps):
        A, y, label = equations(crystals, theta, line_error, first=it == 0)
        live = np.abs(A).max(axis=1) > 1e-9                                 # symmetry makes many rows zero
        A, y, label = A[live], y[live], [x for x, k in zip(label, live) if k]
        trial = [estimate(A, y, P) for _, _, P in choices]
        best = int(np.argmax([t[2] for t in trial]))
        new, cov, _, loo = trial[best]
        step = np.abs(A @ (new - theta)).max()
        theta = new if it < 10 else 0.5 * (new + theta)
        last = dict(theta=theta, cov=cov, loo=loo, label=label, strength=choices[best][0], smooth=choices[best][1], converged=step < 0.05)
        if last["converged"]:
            break
    return last


def before_after(crystal, theta, result=None):
    """[(kind, measured or None, GRACE, corrected, left out or None)] for the measured lines of a crystal."""
    vib0, vib = crystal.vibrations(np.zeros(crystal.size)), crystal.vibrations(theta)
    left = {} if result is None else {(x[0].name, x[1], x[2]): to_cm(from_cm(x[2]) - r * x[4]) for x, r in zip(result["label"], result["loo"]) if x}
    out = []
    for kind, seen in crystal.seen.items():
        k0 = assign([x[0] for x in vib0[kind]], seen); k1 = assign([x[0] for x in vib[kind]], seen)
        out += [(kind, m, vib0[kind][a][0], vib[kind][b][0], left.get((crystal.name, kind, m))) for m, a, b in zip(seen, k0, k1)]
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Input, report, figure
# ──────────────────────────────────────────────────────────────────────────────

def read_measured(path):
    """[(name, atoms, {raman: [...], infrared: [...]})] from the text file."""
    out, here = [], os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            w = line.split("#")[0].split()
            if not w:
                continue
            if w[0].lower() in ("raman", "infrared"):
                if not out:
                    raise ValueError(f"{path}, line {number}: a structure file must come first")
                try:
                    out[-1][2][w[0].lower()] = [float(x) for x in w[1:]]
                except ValueError:
                    raise ValueError(f"{path}, line {number}: expected frequencies in cm⁻¹") from None
            else:
                file = os.path.join(here, line.split("#")[0].strip())
                if not os.path.exists(file):
                    raise ValueError(f"{path}, line {number}: {file} not found (allowed keywords: raman, infrared)")
                out.append((os.path.splitext(os.path.basename(file))[0], read(file, format="vasp"), {}))
    if not out:
        raise ValueError(f"{path} contains no structures")
    if len({x[0] for x in out}) < len(out):
        raise ValueError(f"{path}: two structures have the same name")
    return out


def rms(rows, column):
    x = [r[column] / r[1] - 1 for r in rows if r[column] is not None]
    return 100 * np.sqrt(np.mean(np.square(x))) if x else float("nan")


def table(name, rows, left_out):
    out = [f"{name}", "   kind      measured    GRACE  corrected" + ("  left out" if left_out else "")]
    return out + [f"   {k:9s} {m:8.0f} {a:8.0f} {b:9.0f}" + (f" {c:9.0f}" if left_out and c is not None else "") for k, m, a, b, c in rows]


def plot(groups, filename="calibrate.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4.4), squeeze=False)
    for ax, (title, rows, column) in zip(axes[0], groups):
        m = np.array([r[1] for r in rows])
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(m, [100 * (r[2] / r[1] - 1) for r in rows], "o", mfc="none", color="#c4572e", label=f"GRACE ({rms(rows, 2):.1f} %)")
        ax.plot(m, [100 * (r[column] / r[1] - 1) for r in rows], "o", color="#2a6fbb", label=f"corrected ({rms(rows, column):.1f} %)")
        ax.set(xlabel="measured frequency (cm⁻¹)", ylabel="error (%)"); ax.set_title(title, fontsize=11); ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(filename, dpi=200); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Correct a GRACE model with measured lattice constants and vibration frequencies, without DFT.")
    p.add_argument("--measured", required=True, help="Text file with measured crystals (format: see the top of calibrate.py or the guide).")
    p.add_argument("--test", help="Measured crystals that are not used in the fit, same format.")
    p.add_argument("--predict", nargs="+", default=[], help="Structures (POSCAR) whose lines are predicted with error bars.")
    p.add_argument("--model", default=MODEL, help=f"GRACE model (default: {MODEL}).")
    p.add_argument("--line_error", type=float, default=1.0, help="Error of the measured lines, %% (default: 1), added to 3 cm⁻¹.")
    p.add_argument("--output", default="calibration.json", help="File for the correction (default: calibration.json).")
    args = p.parse_args()
    if args.line_error <= 0:
        p.error("--line_error must be positive")
    for path in [args.measured, args.test, *args.predict]:
        if path and not os.path.exists(path):
            print(f"Error: {path} not found."); sys.exit(1)
    try:
        data, test = read_measured(args.measured), read_measured(args.test) if args.test else []
        if not any(d for _, _, d in data):
            raise ValueError(f"{args.measured} contains no measured lines")
        pairs = sorted({pair_name(x, y) for _, a, _ in data                 # only pairs that meet in a measured crystal
                        for x, y in itertools.combinations_with_replacement(sorted(set(a.get_chemical_symbols())), 2)})
        base = load_calculator(args.model)
        crystals = []
        for name, atoms, d in data:
            print(f"{name}: {len(primitive(atoms))} atoms", flush=True)
            crystals.append(Crystal(atoms, base, pairs, name, **d))
        result = fit(crystals, pairs, args.line_error)
    except ValueError as err:
        print(f"Error: {err}"); sys.exit(1)
    theta, m = result["theta"], len(CENTERS)
    correction = dict(model=args.model, scale=float(theta[0]), pairs={q: theta[1 + k * m:1 + (k + 1) * m].tolist() for k, q in enumerate(pairs)},
                      centers=CENTERS.tolist(), width=WIDTH, cutoff=CUTOFF, fitted_to=[c.name for c in crystals])
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(correction, f, indent=1)
    calc = CorrectedCalculator(base, correction["scale"], correction["pairs"])

    lines = [f"Model {args.model}; correction from {len(crystals)} crystal(s) and {sum(x is not None for x in result['label'])} measured lines",
             f"General factor 1 + a = {1 + theta[0]:.3f} ± {np.sqrt(result['cov'][0, 0]):.3f}; pair functions for {', '.join(pairs)}, smooth over {result['smooth']:g} Å"]
    if not result["converged"]:
        lines.append("WARNING: the assignment of the lines did not settle; check it below, or leave out doubtful lines")
    fitted = [(c.name, before_after(c, theta, result)) for c in crystals]
    lines.append("")
    for name, rows in fitted:
        lines += table(name, rows, True)
    every = [r for _, rows in fitted for r in rows]
    lines += ["", f"Error of the lines (rms): GRACE {rms(every, 2):.1f} %, corrected {rms(every, 3):.1f} %, "
                  f"lines left out of the fit {rms(every, 4):.1f} %"]
    if rms(every, 4) > rms(every, 2):
        lines.append("WARNING: lines that are left out are predicted worse than by GRACE alone: do not use this correction")
    groups, seen = [("fitted crystals, each line left out in turn", every, 4)], []

    for name, atoms, d in test:                                             # both models relax the crystal themselves
        first, last = (Crystal(relax(primitive(atoms), c, fmax=2e-3)[0], c, pairs, name, **d) for c in (base, calc))
        zero = np.zeros(first.size)
        rows = [(k, x, a, b, None) for (k, x, a, _, _), (_, _, b, _, _) in zip(before_after(first, zero), before_after(last, zero))]
        density = [c.atoms.get_masses().sum() / c.atoms.get_volume() / (atoms.get_masses().sum() / atoms.get_volume()) - 1 for c in (first, last)]
        lines += [""] + table(f"{name} (not in the fit); density: GRACE {100 * density[0]:+.1f} %, corrected {100 * density[1]:+.1f} %", rows, False)
        seen += rows
    if seen:
        lines += ["", f"Error of the lines of new crystals (rms): GRACE {rms(seen, 2):.1f} %, corrected {rms(seen, 3):.1f} %"]
        groups.append(("crystals that were not in the fit", seen, 3))

    for path in args.predict:
        atoms, ok = relax(primitive(read(path, format="vasp")), calc, fmax=2e-3)
        missing = {pair_name(a, b) for a, b in itertools.combinations_with_replacement(sorted(set(atoms.get_chemical_symbols())), 2)} - set(pairs)
        c = Crystal(atoms, base, pairs, os.path.basename(path)); vib = c.vibrations(theta)
        lines += ["", f"{path}: predicted lines in cm⁻¹" + ("" if ok else "  WARNING: the relaxation did not converge")
                  + (f"  (no pair function for {', '.join(sorted(missing))})" if missing else "")]
        for kind, v in vib.items():
            text = [f"{x[0]:.0f} ± {np.sqrt(x[1] @ result['cov'] @ x[1]) * abs(x[0]) / (2 * abs(from_cm(x[0]))):.0f}" for x in v if abs(x[0]) > 1]
            lines.append(f"   {kind:9s} {', '.join(text)}")

    lines += ["", f"Use it in every vasp-grace tool with:  --model {args.model}+{args.output}"]
    text = "\n".join(lines)
    with open("calibrate_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open("calibrate.dat", "w", encoding="utf-8") as f:
        f.write("# crystal  kind  measured  GRACE  corrected  left_out (cm-1; nan if the crystal was not in the fit)\n")
        for name, rows in fitted + ([("test", seen)] if seen else []):
            f.writelines(f"{name.replace(' ', '_')} {k} {m:.1f} {a:.1f} {b:.1f} {float('nan') if c is None else c:.1f}\n" for k, m, a, b, c in rows)
    plot(groups)
    print("\n" + text + f"\n\nWritten: {args.output}, calibrate_summary.txt, calibrate.dat, calibrate.png")


if __name__ == "__main__":
    main()
