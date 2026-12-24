#!/usr/bin/env python3
"""
compute.py

What can a crystal compute? Treats the lattice as a physical computer: bits arrive as
terahertz pulses, the anharmonic vibrations mix them, and the answer is read from how
the atoms move. The tool finds which logic a given crystal can do, which vibration
holds the result, and what symmetry forbids.

How it works
------------
A train of pulses drives one infrared phonon; bit 1 or 0 sets the sign of the field.
The atoms remember earlier pulses for as long as the vibrations ring, and anharmonic
coupling multiplies them. A linear readout (fixed weights on the measured displacements)
then gives the answer. This is a reservoir computer; the crystal does the nonlinear part.

    1. Phonons at Γ, and all cubic and quartic couplings between them, from GRACE forces.
    2. The equations of motion of all modes under random bits, with damping.
    3. Readout with noise (--noise), trained on one part of the bits, scored on the rest.

Selection rules for logic
-------------------------
Let g be a symmetry of the crystal that reverses the driven vibration. Reversing every
bit is then the same as applying g, so
    - modes even under g hold only functions with f(-x) = f(x):   XOR
    - modes odd under g hold only functions with f(-x) = -f(x):   memory, majority, 3-bit parity
    - modes that are neither even nor odd do not move at all.
The rules are exact for the crystal at Γ, to all orders in the light. Without such a g
(polar axis along the light) there is no restriction. AND and OR need no nonlinear
crystal: memory of two bits and a threshold are enough, so they are not listed.

Usage
-----
    grace-compute --poscar POSCAR                       # every infrared mode as the input
    grace-compute --poscar POSCAR --quality 100         # longer-lived vibrations
    grace-compute --poscar POSCAR --verify              # check against direct dynamics

Outputs
-------
    compute.dat           for each input mode: memory, nonlinear capacity, gate accuracies
    compute_modes.dat     for each input mode and vibration: parity, movement, accuracies
    compute.png, compute_summary.txt

Definitions
-----------
    memory      number of past bits that can be read back (sum of R² over delays)
    pairs       capacity for products of two bits (sum of R² over pairs), the nonlinear
                part that a harmonic crystal does not have
    accuracy    balanced: the mean of the accuracies on zeros and on ones; 50 % is a guess

Limits: the whole illuminated volume moves together (Γ modes, fixed cell). The damping is
an input: every mode loses its energy with the same quality factor. The light is set
through the energy it leaves in the crystal, because its field needs Born charges; the
heat of a long pulse train must be removed. Reading every mode
is an upper bound for an experiment. The accuracies hold for the noise given.

References: H. Jaeger and H. Haas, Science 304, 78 (2004) (reservoir computing);
J. Dambre et al., Sci. Rep. 2, 514 (2012) (information processing capacity);
M. Först et al., Nat. Phys. 7, 854 (2011) (nonlinear phononics).
"""

import os
import sys
import argparse
from itertools import combinations, permutations

import numpy as np
from ase import units
from ase.io import read

try:
    from ..calculator import load_calculator, DEFAULT_MODEL
    from .chirality import chirality_report
    from .light import GammaModes, directions, largest, primitive, refine, relax
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator, DEFAULT_MODEL
    from vasp_grace.condmat.chirality import chirality_report
    from vasp_grace.condmat.light import GammaModes, directions, largest, primitive, refine, relax

PS = 1000 * units.fs
WASH = 16           # bits before the readout starts
# gates of the current bit and the one or two before it, for bits x = ±1
GATES = {
    "XOR": lambda a, b, c: -a * b,
    "majority": lambda a, b, c: np.sign(a + b + c),
    "3-bit parity": lambda a, b, c: a * b * c,
}
NEEDS = {"XOR": "even", "majority": "odd", "3-bit parity": "odd"}


# ──────────────────────────────────────────────────────────────────────────────
# The crystal as a set of coupled oscillators
# ──────────────────────────────────────────────────────────────────────────────

def triples(n):
    """
    Displacements that give every quartic coupling. A force measured at modes (i, j, l)
    gives the couplings {i, j, l, k} for all k, so not every triple is needed: Turán's
    construction covers all sets of four different modes with about 4/9 of them.
    """
    out = [(i, i, j) for i in range(n) for j in range(n)]
    g = np.arange(n) % 3
    for i, j, k in combinations(range(n), 3):
        c = np.bincount(g[[i, j, k]], minlength=3)
        if c.max() == 3 or (c.max() == 2 and c[(int(c.argmax()) + 1) % 3] == 1):
            out.append((i, j, k))
    return out


class Lattice:
    """
    Force on mode k:  -ω_k² Q_k + Σ C_kij Q_i Q_j + Σ D_kijl Q_i Q_j Q_l,  for the modes
    at Γ of the primitive cell. C and D are symmetric in all indices and under the space
    group. h: displacement of the largest-moving atom for one mode (Å).
    """

    def __init__(self, modes, h=0.04):
        self.modes, self.w2 = modes, modes.w2
        n = len(self.w2)
        # largest atomic displacement (Å) for a unit of each mode coordinate
        self.size = np.array([largest(modes.vecs[:, k] / modes.root_m) for k in range(n)])
        a = h / self.size
        rest = modes.vecs.T @ (modes.f0 / modes.root_m)
        known = {}

        def parts(*index):
            """Even and odd anharmonic force for the sum of these mode displacements."""
            index = tuple(sorted(index))
            if index not in known:
                Q = np.zeros(n)
                np.add.at(Q, list(index), a[list(index)])
                plus, minus = self.direct(Q), self.direct(-Q)
                known[index] = (plus + minus) / 2 - rest, (plus - minus) / 2 + self.w2 * Q
            return known[index]

        C = np.zeros((n, n, n))
        for i in range(n):
            for j in range(i + 1):
                C[:, i, j] = C[:, j, i] = (parts(i, j)[0] - parts(i)[0] - parts(j)[0]) / (2 * a[i] * a[j])
        C = sum(C.transpose(p) for p in permutations(range(3))) / 6
        total, count = np.zeros((n,) * 4), np.zeros((n,) * 4)
        for i, j, k in triples(n):
            f = (parts(i, j, k)[1] - parts(i, j)[1] - parts(i, k)[1] - parts(j, k)[1]
                 + parts(i)[1] + parts(j)[1] + parts(k)[1]) / (6 * a[i] * a[j] * a[k])
            total[:, i, j, k] += f
            count[:, i, j, k] += 1
        total, count = (sum(x.transpose(p) for p in permutations(range(4))) for x in (total, count))
        D = total / count
        self.reps = [modes.vecs.T @ G @ modes.vecs for _, G in modes.ops]
        C = sum(np.einsum("abc,ai,bj,ck->ijk", C, g, g, g, optimize=True) for g in self.reps) / len(self.reps)
        D = sum(np.einsum("abcd,ai,bj,ck,dl->ijkl", D, g, g, g, g, optimize=True) for g in self.reps) / len(self.reps)
        self.set_couplings(C, D)

    def direct(self, Q):
        """Force on the modes from the potential itself."""
        m = self.modes
        return m.vecs.T @ (m.forces(m.vecs @ Q / m.root_m) / m.root_m)

    def set_couplings(self, C, D):
        n = len(self.w2)
        i, j = self.pairs = np.triu_indices(n)
        twice = np.where(i == j, 1.0, 2.0)
        self.C, self.D = C, D
        self._c, self._d = (C[:, i, j] * twice).T, (D[:, :, i, j].reshape(n * n, -1) * twice).T

    def force(self, Q):
        """Q (batch, modes)."""
        n = Q.shape[1]
        M = Q[:, self.pairs[0]] * Q[:, self.pairs[1]]
        return -self.w2 * Q + M @ self._c + np.einsum("bkj,bj->bk", (M @ self._d).reshape(-1, n, n), Q)

    def best_direction(self, s):
        """Unit vector over all modes: the direction within the degenerate set s that moves
        the other modes most. It is a symmetry axis in nearly all cases."""
        q = self.C[:, s][:, :, s]

        def strength(c):
            return float(np.linalg.norm(np.einsum("kab,a,b->k", q, c, c) / self.w2 * self.size))

        trial = directions(len(s))
        c = trial[int(np.argmax([strength(x) for x in trial]))]
        out = np.zeros(len(self.w2))
        out[s] = refine(strength, c)
        return out


def parity(lattice, pump, tol=1e-3):
    """
    (basis U, parity of each column): "even", "odd", "still", or "any" where no symmetry
    reverses the pump. The basis mixes modes only within a degenerate set.
    """
    n = len(pump)
    keep = [g for g in lattice.reps if np.allclose(g @ pump, pump, atol=tol)]
    flip = [g for g in lattice.reps if np.allclose(g @ pump, -pump, atol=tol)]
    size = len(keep) + len(flip)
    even, odd = (sum(keep) + sum(flip)) / size, (sum(keep) - sum(flip)) / size
    U, kind = np.zeros((n, n)), []
    for s in lattice.modes.sets:
        x, rot = np.linalg.eigh((even - odd if flip else even)[np.ix_(s, s)])
        U[np.ix_(s, range(s[0], s[0] + len(s)))] = rot
        kind += ["still" if abs(v) < 0.5 else ("any" if not flip else ("even" if v > 0 else "odd")) for v in x]
    return U, kind


# ──────────────────────────────────────────────────────────────────────────────
# Pulses in, displacements out
# ──────────────────────────────────────────────────────────────────────────────

def drive(force, w2, pump, bits, reach, quality=50.0, pulse=0.5, samples=4):
    """
    Response to pulse trains. bits (batch, T) holds ±1. The field has the frequency of the
    pumped mode; each pulse lasts a whole number of its periods, close to `pulse` ps.
    reach: amplitude of the pumped mode that a steady field would give without anharmonicity.
    Returns (Q at `samples` times in each pulse: (batch, T, samples, modes), pulse length in
    ps, absorbed energy per pulse in eV per cell).
    """
    w = np.sqrt(w2)
    wp = float(np.sqrt(pump**2 @ w2))
    cycles = max(1, round(pulse * PS * wp / (2 * np.pi)))
    length = cycles * 2 * np.pi / wp
    every = int(np.ceil(length * w.max() / (2 * np.pi) * 24 / samples))
    dt = length / (every * samples)
    loss = np.exp(-w / quality * dt / 2)
    field = reach * wp**2 / quality * np.cos(wp * dt * np.arange(every * samples + 1))
    batch, T = bits.shape
    Q, P = np.zeros((batch, len(w))), np.zeros((batch, len(w)))
    out, work = np.empty((batch, T, samples, len(w))), 0.0
    f = force(Q)
    for t in range(T):
        push = bits[:, t:t + 1] * pump
        for s in range(every * samples):
            P = P * loss + dt / 2 * (f + field[s] * push)
            Q = Q + dt * P
            f = force(Q)
            work += dt * (field[s] + field[s + 1]) / 2 * float((P * push).sum())
            P = (P + dt / 2 * (f + field[s + 1] * push)) * loss
            if (s + 1) % every == 0:
                out[:, t, (s + 1) // every - 1] = Q
        if not np.abs(Q).max() < 1e3 * abs(reach):
            raise ValueError("the motion grows without limit")
    return out, length / PS, work / (batch * T)


def readout(X, Y, train):
    """Best linear readout: (R² on unseen bits for each column of Y, predictions there)."""
    mean, std = X[train].mean(axis=0), X[train].std(axis=0)
    A = np.c_[(X - mean) / np.where(std > 0, std, 1), np.ones(len(X))]
    G = A[train].T @ A[train] + 1e-6 * train.sum() * np.eye(A.shape[1])
    p = A[~train] @ np.linalg.solve(G, A[train].T @ Y[train])
    return 1 - ((p - Y[~train])**2).mean(axis=0) / Y[~train].var(axis=0), p


def balanced(p, y):
    """Mean of the accuracies on zeros and on ones."""
    return float(np.mean([(np.sign(p[y == v]) == v).mean() for v in (-1, 1)]))


def reach_for(lattice, pump, energy, quality, pulse):
    """The `reach` of drive() at which each pulse leaves `energy` (eV per cell) on average,
    without anharmonicity."""
    w2 = np.array([pump**2 @ lattice.w2])
    bits = np.random.default_rng(0).choice([-1.0, 1.0], (400, 24))
    return float(np.sqrt(energy / drive(lambda Q: -w2 * Q, w2, np.ones(1), bits, 1.0, quality, pulse)[2]))


def run(lattice, pump, energy, quality=50.0, noise=1e-4, pulse=0.5, batch=120, length=56, seed=0):
    """What the crystal computes when the vibration `pump` is driven. energy: what each pulse
    leaves in the crystal (eV per cell). noise: of the displacements that are read (Å)."""
    rng = np.random.default_rng(seed)
    bits = rng.choice([-1.0, 1.0], (batch, length))
    m = lattice.modes
    reach = reach_for(lattice, pump, energy, quality, pulse)
    Q, ps, work = drive(lattice.force, lattice.w2, pump, bits, reach, quality, pulse)
    U, kind = parity(lattice, pump)
    size = np.array([largest(m.vecs @ U[:, k] / m.root_m) for k in range(len(pump))])
    X = (Q @ U) * size                                   # Å, largest-moving atom of each mode
    moves = np.sqrt((X[:, WASH:]**2).mean(axis=(0, 1, 2)))
    X = X + rng.normal(0, noise, X.shape)
    X = X[:, WASH:].reshape(-1, *X.shape[2:])

    def past(k):
        return bits[:, WASH - k:length - k].ravel()

    # whole pulse trains are either trained on or tested on
    train = np.arange(len(X)) < 0.7 * len(X)
    allx = X.reshape(len(X), -1)
    lin = np.stack([past(k) for k in range(WASH - 1)], axis=1)
    two = np.stack([past(i) * past(j) for i, j in combinations(range(6), 2)], axis=1)
    # chance level: bits that the crystal never saw
    null = readout(allx, rng.choice([-1.0, 1.0], (len(X), 60)), train)[0]
    floor = max(0.01, null.mean() + 4 * null.std())
    lin, two = (readout(allx, y, train)[0] for y in (lin, two))
    out = {"thz": float(np.sqrt(pump**2 @ lattice.w2)) * PS / (2 * np.pi), "ps": ps, "work": work, "parity": kind,
           "moves": moves, "driven": float(np.sqrt((moves**2)[np.abs(pump @ U) > 1e-6].sum())), "memory": float(lin[lin > floor].sum()), "pairs": float(two[two > floor].sum()),
           "gates": {}, "modes": {}, "basis": U}
    for name, gate in GATES.items():
        y = gate(past(0), past(1), past(2))[:, None]
        out["gates"][name] = balanced(readout(allx, y, train)[1][:, 0], y[~train, 0])
        out["modes"][name] = np.array([balanced(readout(X[:, :, k], y, train)[1][:, 0], y[~train, 0])
                                       for k in range(len(pump))])
    return out


def verify(lattice, pump, energy, quality=50.0, pulse=0.5, length=8, seed=1, noise=1e-4):
    """
    Relative error of the displacements against dynamics with the potential itself: (driven
    vibration, all others). The second is None if the others move less than the noise (Å).
    """
    bits = np.random.default_rng(seed).choice([-1.0, 1.0], (1, length))
    reach = reach_for(lattice, pump, energy, quality, pulse)
    a, b = (drive(f, lattice.w2, pump, bits, reach, quality, pulse)[0] * lattice.size
            for f in (lattice.force, lambda Q: lattice.direct(Q[0])[None]))
    out = []
    for x in (np.abs(pump) > 1e-6, np.abs(pump) <= 1e-6):
        size = np.sqrt((b[..., x]**2).mean(axis=(0, 1, 2)).sum()) if x.any() else 0.0
        out.append(float(np.sqrt(((a - b)[..., x]**2).mean(axis=(0, 1, 2)).sum()) / size) if size > noise else None)
    return tuple(out)


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def plot(results, thz, title):
    import matplotlib.pyplot as plt
    z = np.array([r["modes"]["XOR"] for r in results]) * 100
    fig, ax = plt.subplots(figsize=(2.6 + 0.42 * z.shape[1], 1.7 + 0.42 * len(results)))
    im = ax.imshow(z, vmin=50, vmax=100, cmap="Blues", aspect="auto")
    mark = {"even": "+", "odd": "−", "still": "·", "any": ""}
    for i, r in enumerate(results):
        for k, x in enumerate(r["parity"]):
            ax.text(k, i, mark[x], ha="center", va="center", color="white" if z[i, k] > 80 else "0.3")
    ax.set_xticks(range(len(thz)), [f"{x:.1f}" for x in thz], rotation=90)
    ax.set_yticks(range(len(results)), [f"{r['thz']:.1f}" for r in results])
    ax.set(xlabel="Vibration that is read (THz);  + even,  − odd,  · still by symmetry", ylabel="Light (THz)",
           title=f"{title}: XOR of two pulses, read from one vibration")
    fig.colorbar(im, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig("compute.png", dpi=200)
    plt.close(fig)


def describe(name, results, thz):
    """One line for a gate: who computes it, or why nobody can."""
    need = NEEDS[name]
    r = max(results, key=lambda r: r["gates"][name])
    allowed = [any(p in (need, "any") for p in r["parity"]) for r in results]
    if not any(allowed):
        return f"  {name:13s}   --     impossible in this crystal: no {need} vibration, whatever the pulse"
    one = max(results, key=lambda r: r["modes"][name].max())
    k = int(one["modes"][name].argmax())
    acc = one["modes"][name][k]
    if max(acc, r["gates"][name]) < 0.6:
        return f"  {name:13s} {100 * acc:5.1f} %  allowed by symmetry, but too weak at this energy and noise"
    return (f"  {name:13s} {100 * acc:5.1f} %  light at {one['thz']:.2f} THz, read from the vibration at {thz[k]:.2f} THz "
            f"({one['parity'][k]}); all vibrations {100 * r['gates'][name]:.1f} %")


def main():
    p = argparse.ArgumentParser(description="What can this crystal compute with light pulses, and which vibration holds the answer?")
    p.add_argument("--poscar", default="POSCAR", help="Crystal structure (default: POSCAR).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"GRACE model (default: {DEFAULT_MODEL}).")
    p.add_argument("--quality", type=float, default=50, help="Quality factor of the vibrations, frequency / linewidth (default: 50).")
    p.add_argument("--energy", type=float, default=1.0, help="Energy that each pulse leaves in the crystal, meV per atom (default: 1).")
    p.add_argument("--noise", type=float, default=0.1, help="Noise of the displacements that are read, mÅ (default: 0.1).")
    p.add_argument("--pulse", type=float, default=0.5, help="Length of one pulse, ps (default: 0.5).")
    p.add_argument("--max_atoms", type=int, default=10, help="Refuse larger primitive cells (default: 10). Cost grows as atoms cubed.")
    p.add_argument("--no_relax", action="store_true", help="Use the structure as given.")
    p.add_argument("--verify", action="store_true", help="Compare with dynamics on the potential itself (slower).")
    args = p.parse_args()
    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)
    if min(args.quality, args.energy, args.noise, args.pulse) <= 0:
        p.error("--quality, --energy, --noise and --pulse must be positive")
    try:
        atoms = primitive(read(args.poscar, format="vasp"))
        if not 1 < len(atoms) <= args.max_atoms:
            raise ValueError(f"the primitive cell has {len(atoms)} atoms; this tool needs 2 to {args.max_atoms} (--max_atoms)")
    except ValueError as err:
        print(f"Error: {err}"); sys.exit(1)
    calc, ok = load_calculator(args.model), True
    if args.no_relax:
        atoms.calc = calc
    else:
        atoms, ok = relax(atoms, calc)
    sg = chirality_report(atoms)
    modes = GammaModes(atoms, calc)
    lines = [f"{atoms.get_chemical_formula()}, {sg['sg_symbol']} ({sg['sg_number']}); model {args.model}",
             f"Each pulse leaves {args.energy:g} meV per atom; readout noise {args.noise:g} mÅ, quality factor {args.quality:g}"]
    if not ok:
        lines.append("WARNING: the relaxation did not converge")
    if modes.thz[0] < 0.3:
        print(lines[0]); print(f"Error: unstable or nearly unstable mode at Γ ({modes.thz[0]:.2f} THz)."); sys.exit(1)
    if not any(modes.infrared):
        print(lines[0] + "\nNo infrared-active vibration: light cannot give this crystal any input."); sys.exit(0)
    print(f"{lines[0]}\nCouplings between {len(modes.w2)} vibrations: "
          f"{2 * (len(triples(len(modes.w2))) + len(modes.w2) * (len(modes.w2) + 3) // 2)} force calculations at most")
    lattice = Lattice(modes)

    results, failed, energy = [], [], 1e-3 * args.energy * len(atoms)
    for s, active in zip(modes.sets, modes.infrared):
        if active:
            pump = lattice.best_direction(s)
            try:
                results.append(run(lattice, pump, energy, args.quality, 1e-3 * args.noise, args.pulse))
                results[-1]["pump"] = pump
            except ValueError as err:
                failed.append(f"WARNING: light at {np.mean(modes.thz[s]):.2f} THz: {err}; lower --energy")
    if not results:
        print("\n".join(failed)); sys.exit(1)
    names = list(GATES)
    lines += ["", " light THz  Gbit/s  memory  pairs  motion mÅ  " + "  ".join(f"{x:>12s}" for x in names)]
    for r in results:
        lines.append(f"{r['thz']:10.2f} {1e3 / r['ps']:7.0f} {r['memory']:7.2f} {r['pairs']:6.2f} {1e3 * r['driven']:10.1f}  "
                     + "  ".join(f"{100 * r['gates'][x]:10.1f} %" for x in names))
    lines += ["", "Logic, read from a single vibration:"] + [describe(x, results, modes.thz) for x in names]
    # the rule against the simulation
    wrong = [(r["thz"], modes.thz[k]) for r in results for k, x in enumerate(r["parity"])
             if (x in ("odd", "still") and r["modes"]["XOR"][k] > 0.6) or (x in ("even", "still") and r["modes"]["majority"][k] > 0.6)]
    if all("any" in r["parity"] for r in results):
        lines += ["", "No symmetry of this crystal reverses the driven vibrations: no logic is forbidden."]
    else:
        lines += ["", "Symmetry rule (XOR only in even vibrations, majority only in odd ones): "
                  + ("holds for every vibration." if not wrong else f"BROKEN for {wrong}: please report this.")]
    lines += failed
    if args.verify:
        best = max(results, key=lambda r: r["pairs"])
        e = verify(lattice, best["pump"], energy, args.quality, args.pulse, noise=1e-3 * args.noise)
        lines.append(f"Against dynamics on the potential itself, light at {best['thz']:.2f} THz: "
                     + ", ".join(f"error {100 * x:.1f} % for the {n}" for x, n in zip(e, ("driven vibration", "others")) if x is not None))
        if max(x for x in e if x is not None) > 0.2:
            lines.append("WARNING: the couplings do not describe motion this large; lower --energy")

    with open("compute.dat", "w", encoding="utf-8") as f:
        f.write("# light_THz  pulse_ps  memory_bits  pairs  absorbed_meV/pulse/cell  "
                + "  ".join(x.replace(" ", "_") for x in names) + "\n")
        for r in results:
            f.write(f"{r['thz']:9.4f} {r['ps']:8.4f} {r['memory']:8.3f} {r['pairs']:8.3f} {1e3 * r['work']:10.4f} "
                    + " ".join(f"{r['gates'][x]:7.4f}" for x in names) + "\n")
    with open("compute_modes.dat", "w", encoding="utf-8") as f:
        f.write("# light_THz  read_THz  parity  rms_motion_A  " + "  ".join(x.replace(" ", "_") for x in names) + "\n")
        for r in results:
            for k, nu in enumerate(modes.thz):
                f.write(f"{r['thz']:9.4f} {nu:9.4f} {r['parity'][k]:>6s} {r['moves'][k]:11.6f} "
                        + " ".join(f"{r['modes'][x][k]:7.4f}" for x in names) + "\n")
    text = "\n".join(lines)
    with open("compute_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    plot(results, modes.thz, atoms.get_chemical_formula())
    print("\n" + text + "\n\nWritten: compute.dat, compute_modes.dat, compute_summary.txt, compute.png")


if __name__ == "__main__":
    main()
