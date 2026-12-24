#!/usr/bin/env python3
"""
choreography.py

Crystals whose order is in the motion. Finds the vibrations in which the atoms of a
cubic crystal circle around all four threefold axes at once, in step, so that the
motion keeps every symmetry of the crystal although no snapshot does.

Such order was proposed by L. Boyle, J. Y. Khoo and K. Smith, PRL 116, 015503 (2016),
for satellites and, as an open question, for matter: a choreographic crystal.

What symmetry says (no potential needed)
    - A doubly degenerate mode at Γ has two states a, b. In a cos ωt + b sin ωt every
      operation of the crystal only shifts the time or reverses it.
    - In a cubic crystal the atoms then turn about different axes and their angular
      momenta cancel. In any other crystal a net rotation about the main axis is
      allowed: an ordinary circular phonon, see grace-chiral-phonons.
    - Atoms on a threefold axis, except at a cubic site, always have such patterns, one
      for every four atoms of the orbit in the primitive cell, and move on perfect circles
      around their axis. All 36 cubic space groups have such sites.
    - The score of a site ("choreography" in the paper) is the number of operations per
      atom, here the order of the site symmetry: 3, 6 or 12. The paper found 12 to be the
      highest for satellites; crystals reach it at the .-3m sites of Pn-3m, Fd-3m and
      Im-3m (Cu in Cu2O, the pyrochlore sites).
    - The sense. "Forwards" means here that a turn by 120° about [1 1 1] is a step of 1/3
      round ahead. Atoms on threefold axes then all turn right-handed about [1 1 1],
      [1 -1 -1], [-1 1 -1] or [-1 -1 1], in every crystal (axes of the cubic cell).
    - The two senses of the dance are opposite under time reversal. The angular momenta
      have the symmetry of a magnetic order without net moment, all-in-all-out on the
      pyrochlore sites. In a crystal with such an order symmetry allows a linear coupling
      of the two. Hart et al. simulated this for octupolar order and driven Eg phonons.
    - A doubly degenerate mode in which every atom moves on a line keeps all operations
      as well (the chains of A15 crystals). It is counted, but not described.

What the model adds
    frequencies; how many rounds the dance lasts (--lifetime); what happens at a finite
    amplitude (--strength).

    The decay is that of one phonon into two, and of scattering with a thermal phonon,
    from Fermi's golden rule. The coupling at every q is the change of the dynamical
    matrix when the crystal is displaced along the mode. One round is one period, and
    the dance has faded to 1/e in amplitude after ν / (π FWHM) rounds.

Usage
-----
    grace-choreography --sites                               # where to look, no model needed
    grace-choreography --poscar POSCAR                       # the dances of a crystal
    grace-choreography --poscar POSCAR --lifetime            # rounds at 0, 77 and 300 K
    grace-choreography --poscar POSCAR --strength 0.05       # follow it at 0.05 Å

Outputs
-------
    choreography_summary.txt    everything printed
    choreography.dat            per atom: circle, angular momentum, phase
    choreography.png            the orbits, and three Bragg peaks over one round
    choreography_*.xyz          one round as a movie, for ASE or OVITO

Limits: modes at Γ only. The lifetime has no defects, isotopes, electrons, spins or
four-phonon terms, which shorten it; errors of the forces can go either way. The coupling
to a magnetic order is a statement of symmetry; its strength is not computed.

References: L. Boyle et al., PRL 116, 015503 (2016); J. Montaldi, M. Roberts and I.
Stewart, Phil. Trans. R. Soc. A 325, 237 (1988) (why such motions exist at finite
amplitude); K. Hart et al., PRL 134, 246701 (2025) (driven Eg phonons select the sign of an
octupolar order); arXiv:2606.06909 (2026) (the two senses of the E modes of CoSi told apart
by circularly polarized Raman scattering); S. K. Das et al., arXiv:2605.08490 (2026) (phonons with staggered angular
momentum as a field on antiferromagnetic order).
"""

import os
import sys
import argparse
import itertools
import numpy as np
import spglib
from ase import Atoms, units
from ase.io import read, write

try:
    from ..calculator import load_calculator
    from .light import GammaModes, operations, primitive, relax, THZ_TO_CM
    from .phonon_tools import have_phonopy
except ImportError:  # run as a plain script; needs vasp_grace installed
    from vasp_grace.calculator import load_calculator
    from vasp_grace.condmat.light import GammaModes, operations, primitive, relax, THZ_TO_CM
    from vasp_grace.condmat.phonon_tools import have_phonopy

MODEL = "GRACE-2L-OMAT-large-ft-E"
HBAR = units._hbar / units._e * units.s                      # eV · (ASE time unit)
PER_CM = 2 * np.pi * units._c * 100 / units.s                # 1 cm⁻¹ as an angular frequency, ASE units


# ──────────────────────────────────────────────────────────────────────────────
# Symmetry: sites and dances
# ──────────────────────────────────────────────────────────────────────────────

TURN = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])          # 120° about [1 1 1], right-handed: x to y to z


def is_threefold(R):
    return round(np.linalg.det(R)) == 1 and abs(np.trace(R)) < 1e-6


def host_sites(ops, n):
    """
    For each of the n atoms: (order of the site symmetry, True if the atom hosts the
    dance). It does on a threefold axis, unless several of them meet there.
    """
    out = []
    for i in range(n):
        site = [R for R, D in ops if np.abs(D[3 * i:3 * i + 3, 3 * i:3 * i + 3]).max() > 1e-6]
        out.append((len(site), sum(is_threefold(R) for R in site) == 2))
    return out


def cubic_sites():
    """
    Every kind of site in the 36 cubic space groups that hosts the dance, from symmetry
    alone: rows (number, symbol, Wyckoff position, score, atoms per primitive cell).
    """
    halls = {spglib.get_spacegroup_type(h).number: h for h in range(489, 531)}         # last setting of each group
    rows = []
    for number, hall in sorted((n, h) for n, h in halls.items() if n >= 195):
        sym = spglib.get_symmetry_from_database(hall)
        W, t = sym["rotations"], sym["translations"]
        centring = int((W == np.eye(3, dtype=int)).all(axis=(1, 2)).sum())
        found = {}
        for b in t[(W == TURN).all(axis=(1, 2))]:
            for n in itertools.product((-1, 0, 1), repeat=3):
                if abs(sum(b + n)) > 1e-6:                                             # a screw axis has no fixed points
                    continue
                start = np.linalg.lstsq(np.eye(3) - TURN, b + n, rcond=None)[0]
                for s in [*np.arange(48) / 48, 0.0731]:
                    x = start + s
                    images = x @ W.transpose(0, 2, 1) + t
                    site = W[(np.abs(images - x - np.round(images - x)) < 1e-5).all(axis=1)]
                    if sum(is_threefold(w) for w in site) == 2:
                        key = min(map(tuple, np.round(images % 1, 4) % 1)) if s != 0.0731 else len(site)
                        found.setdefault(key, (len(site), x))
        lines = {k for k in found if isinstance(k, int)}
        for key, (order, x) in found.items():
            if not isinstance(key, int) and order in lines:
                continue                                                               # one more point of a line
            points = []
            for y in ((x @ W.transpose(0, 2, 1) + t) % 1, ([0.0412, 0.1379, 0.2957] @ W.transpose(0, 2, 1) + t) % 1):
                points.append(np.unique(np.round(y, 6) % 1, axis=0))
            data = spglib.get_symmetry_dataset((10 * np.eye(3), np.vstack(points), [1] * len(points[0]) + [2] * len(points[1])))
            letter = data["wyckoffs"][0] if isinstance(data, dict) else data.wyckoffs[0]
            rows.append((number, spglib.get_spacegroup_type(hall).international_short, f"{len(points[0])}{letter}", order,
                         len(points[0]) // centring))
    return sorted(set(rows), key=lambda r: (-r[3], r[0], r[2]))


def action(pair, ops, tol=1e-4):
    """
    What each operation does to the motion pair[:, 0] cos ωt + pair[:, 1] sin ωt:
    (shift in time as a fraction of the period, True if time runs backwards), or None
    if the operation does not keep the motion.
    """
    out = []
    for _, D in ops:
        d = pair.T @ D @ pair
        if np.abs(d @ d.T - np.eye(2)).max() > tol:
            out.append(None)
            continue
        shift = np.arctan2(d[1, 0], d[0, 0]) / (2 * np.pi) % 1
        out.append((round(shift, 6) % 1, bool(np.linalg.det(d) < 0)))
    return out


def best_snapshot(acts):
    """The largest number of operations that keep the crystal as it is at one moment."""
    always = sum(a == (0, False) for a in acts if a)
    mirrors = [a[0] for a in acts if a and a[1]]
    return always + max((sum(abs((m - x + 0.5) % 1 - 0.5) < 1e-4 for m in mirrors) for x in mirrors), default=0)


def angular_momentum(pair):
    """Angular momentum of each atom (N, 3), in ħ per phonon, for the motion above."""
    a, b = pair.reshape(-1, 3, 2).transpose(2, 0, 1) / np.sqrt(2)
    return 2 * np.cross(a, b)


def dances(modes):
    """The doubly degenerate modes that pass the test, with everything symmetry says about them."""
    found = []
    for s in modes.sets:
        if len(s) != 2:
            continue
        pair = modes.vecs[:, s]
        acts = action(pair, modes.ops)
        about_111 = next((a for (R, _), a in zip(modes.ops, acts) if np.allclose(R, TURN, atol=1e-4)), None)
        if about_111 and about_111[0] > 0.5:                          # run it forwards, see the note on the sense
            pair = pair * [1, -1]
            acts = action(pair, modes.ops)
        L = angular_momentum(pair)
        share = (pair.reshape(-1, 6)**2).sum(axis=1) / 2
        if None in acts or np.linalg.matrix_rank(L, tol=1e-4) < 3 or np.linalg.norm(L.sum(axis=0)) > 1e-4:
            continue
        found.append({"set": s, "thz": modes.thz[s[0]], "pair": pair, "actions": acts, "L": L, "share": share,
                      "snapshot": best_snapshot(acts), "circle": np.linalg.norm(L, axis=1) / np.maximum(share, 1e-12)})
    return found


def swarm_overlap(pair, atoms_of_one_kind):
    """
    Overlap (0 to 1) of the orbits of four atoms with the satellites of Boyle et al.,
    p_j(t) = q_j cos(t - 2πj/3), over all ways to pair atoms with satellites and both
    senses. None unless there are four atoms.
    """
    if len(atoms_of_one_kind) != 4:
        return None
    a, b = pair.reshape(-1, 3, 2)[atoms_of_one_kind].transpose(2, 0, 1)
    z = a + 1j * b
    q = np.array([[(-1)**(1 + (k == 0) + (j == k - 1)) for j in range(3)] for k in range(4)])
    p = q * np.exp(2j * np.pi * np.arange(1, 4) / 3)
    return max(abs(np.vdot(w[list(o)], z)) / np.linalg.norm(p) / np.linalg.norm(z)
               for w in (p, p.conj()) for o in itertools.permutations(range(4)))


def magnetic_group(atoms, L):
    """BNS number of the magnetic space group that the angular momenta would have as magnetic moments."""
    data = spglib.get_magnetic_symmetry_dataset((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers,
                                                 np.where(np.abs(L) < 1e-6, 0, L) / np.abs(L).max()), symprec=1e-3)
    if data is None:
        return None
    uni = data["uni_number"] if isinstance(data, dict) else data.uni_number
    kind = spglib.get_magnetic_spacegroup_type(uni)
    return kind["bns_number"] if isinstance(kind, dict) else kind.bns_number


# ──────────────────────────────────────────────────────────────────────────────
# How to start it, and how to see it
# ──────────────────────────────────────────────────────────────────────────────

STRAIN = np.array([np.diag([-1, -1, 2]) / np.sqrt(6), np.diag([1, -1, 0]) / np.sqrt(2)])


def raman_map(pair, ops):
    """
    Matrix T (2, 2): light polarized along the unit vector p pushes the mode with a
    force along T · (p·S p), S the two E combinations of xx, yy, zz. None if symmetry
    forbids it (a mode that light cannot reach in this way).
    """
    X = np.random.default_rng(1).normal(size=(2, 2))
    T = sum((pair.T @ D @ pair) @ X @ np.einsum("aij,ik,bkl,jl->ab", STRAIN, R, STRAIN, R).T for R, D in ops) / len(ops)
    return T if np.abs(T).max() > 1e-6 else None


def two_pulses(T, first=(1, 0, 0), second=(0, 1, 0), delay=1 / 6):
    """
    Two short pulses, the second `delay` periods after the first. Returns the share of
    the energy that goes into the dance a cos ωt + b sin ωt; the rest is in its mirror
    image, the same dance backwards.
    """
    f = [T @ np.einsum("i,aij,j->a", p, STRAIN, p) for p in (first, second)]
    f = [x[0] + 1j * x[1] for x in f]
    turn = np.exp(2j * np.pi * delay)
    forward, backward = abs(f[0] + f[1] / turn)**2, abs(f[0] + f[1] * turn)**2
    return forward / (forward + backward)


def motion(atoms, pair, amplitude, steps=36):
    """Displacements (steps, N, 3) in Å over one round; the largest is `amplitude`."""
    u = pair / np.sqrt(np.repeat(atoms.get_masses(), 3))[:, None]
    t = 2 * np.pi * np.arange(steps) / steps
    path = (np.cos(t)[:, None] * u[:, 0] + np.sin(t)[:, None] * u[:, 1]).reshape(steps, -1, 3)
    return amplitude * path / np.linalg.norm(path, axis=2).max()


def bragg_peaks(atoms, pair, amplitude=0.01, hmax=4):
    """
    The three reflections (hkl), (klh), (lhk) whose intensities the dance changes most.
    Returns (indices, relative intensities (steps, 3), harmonic) with harmonic 1 if they
    follow the dance and 2 if they beat twice per round. X-rays, atoms as point charges.
    """
    a = np.linalg.norm(spglib.standardize_cell((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers))[0][0])
    path = atoms.positions + motion(atoms, pair, amplitude)
    best = None
    peaks = []
    for hkl in sorted(itertools.product(range(-hmax, hmax + 1), repeat=3), key=lambda h: sum(x < 0 for x in h)):
        if hkl > (0, 0, 0) and hkl == max(hkl, hkl[1:] + hkl[:1], hkl[2:] + hkl[:2]) and len(set(hkl)) > 1:
            three = [hkl, hkl[1:] + hkl[:1], hkl[2:] + hkl[:2]]
            G = 2 * np.pi / a * np.array(three)
            turns = atoms.cell.array @ G.T / (2 * np.pi)
            if np.abs(turns - np.round(turns)).max() > 1e-3:
                continue                                              # not a reflection of a centred lattice
            I0 = np.abs(np.exp(1j * atoms.positions @ G.T).T @ atoms.numbers)**2
            I = np.abs(np.einsum("tng,n->tg", np.exp(1j * path @ G.T), atoms.numbers))**2
            peaks.append((three, I0, I))
    strong = 0.01 * max(p[1].max() for p in peaks)
    for harmonic in (1, 2):
        for three, I0, I in peaks:
            if I0.min() > strong:
                size = np.abs(np.fft.fft(I / I0, axis=0)[harmonic]).min() / len(I) * 2
                if size > 1e-7 and (best is None or size > 1.001 * best[3]):      # equal ones: the first
                    best = (three, I / I0, harmonic, size)
        if best:
            return best[:3]
    return None


# ──────────────────────────────────────────────────────────────────────────────
# How long it lasts
# ──────────────────────────────────────────────────────────────────────────────

class Decay:
    """Width of modes at Γ from three-phonon processes."""

    def __init__(self, modes, supercell, mesh=12):
        from phonopy import Phonopy
        from phonopy.structure.atoms import PhonopyAtoms
        a, calc = modes.atoms, modes.atoms.calc
        self.root_m, self.n = modes.root_m, len(a)
        self.phonon = Phonopy(PhonopyAtoms(symbols=a.get_chemical_symbols(), cell=a.cell.array, masses=a.get_masses(),
                                           scaled_positions=modes.r0 @ np.linalg.inv(a.cell.array)),
                              supercell_matrix=np.diag(supercell), primitive_matrix=np.eye(3))
        sc, prim = self.phonon.supercell, self.phonon.primitive
        self.first = prim.p2s_map
        self.origin = [list(self.first).index(i) for i in prim.s2p_map]
        self.big = Atoms(sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
        self.big.calc = calc
        self.r0 = self.big.positions.copy()
        g = (np.arange(mesh) + 0.5) / mesh - 0.5
        self.q = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
        w2, self.e = np.linalg.eigh(self.matrices(self.force_constants(np.zeros(3 * self.n))))
        self.lowest = np.sign(w2.min()) * np.sqrt(abs(w2.min())) / PER_CM
        self.w = np.sqrt(np.maximum(w2, 1e-12))

    def force_constants(self, u, h=0.01):
        """Force constants of the crystal whose cells are all displaced by u (3n) in Å."""
        out = np.zeros((self.n, len(self.big), 3, 3))
        start = self.r0 + np.reshape(u, (-1, 3))[self.origin]
        for k, i in enumerate(self.first):
            for c in range(3):
                for sign in (1, -1):
                    self.big.positions = start
                    self.big.positions[i, c] += sign * h
                    out[k, :, c] -= sign * self.big.get_forces() / (2 * h)
            out[k, i] -= out[k].sum(axis=0)
        return out

    def matrices(self, fc):
        self.phonon.force_constants = fc
        out = []
        for q in self.q:
            self.phonon.dynamical_matrix.run(q)
            out.append(self.phonon.dynamical_matrix.dynamical_matrix.copy())
        return np.array(out)

    def coupling(self, vecs, step=0.02):
        """|coupling|² of a set of degenerate modes with every pair of phonons, their mean."""
        total = 0
        for v in vecs.T:
            u = v / self.root_m
            Q = step / np.linalg.norm(u.reshape(-1, 3), axis=1).max()
            dD = self.matrices((self.force_constants(Q * u) - self.force_constants(-Q * u)) / (2 * Q))
            total = total + np.abs(np.einsum("qai,qab,qbj->qij", self.e.conj(), dD, self.e, optimize=True))**2
        return total / vecs.shape[1]

    def width(self, thz, coupling, T, smearing=4.0):
        """Full width at half maximum in cm⁻¹ at T kelvin; smearing of the energy balance in cm⁻¹."""
        w0, sigma = thz * THZ_TO_CM * PER_CM, smearing * PER_CM
        w1, w2 = self.w[:, :, None], self.w[:, None, :]

        def balance(x):
            return np.exp(-0.5 * (x / sigma)**2) / sigma / np.sqrt(2 * np.pi)

        def number(w):
            return 1 / np.expm1(np.minimum(HBAR * w / (units.kB * T), 500)) if T > 0 else np.zeros_like(w)
        n1, n2 = number(w1), number(w2)
        rate = coupling / (w0 * w1 * w2) * ((1 + n1 + n2) * balance(w0 - w1 - w2) + 2 * (n1 - n2) * balance(w0 + w1 - w2))
        rate = np.where(np.minimum(w1, w2) > 1e-3 * w0, rate, 0)
        return np.pi * HBAR / 8 * rate.sum() / len(self.q) / PER_CM


def default_supercell(cell, length=10.0):
    """Repeats of the primitive cell so that its planes are at least `length` Å apart."""
    height = 1 / np.linalg.norm(np.linalg.inv(np.asarray(cell)), axis=0)
    return [max(2, int(np.ceil(length / h - 1e-6))) for h in height]


def follow(modes, dance, amplitude, rounds=10, steps=60):
    """
    Classical motion of one primitive cell, started in the dance with the largest atom
    `amplitude` Å from its site. Returns (rounds, share of the motion still in this pair
    of modes, sense: +1 the dance, -1 the same dance backwards).
    """
    m, w = modes.root_m, 2 * np.pi * dance["thz"] * 1e12 / units.s
    u = dance["pair"] / m[:, None]
    size = amplitude / max(np.linalg.norm((np.cos(t) * u[:, 0] + np.sin(t) * u[:, 1]).reshape(-1, 3), axis=1).max()
                           for t in np.linspace(0, np.pi, 36))
    x, v = size * u[:, 0], size * w * u[:, 1]
    h, out = 2 * np.pi / w / steps, []
    f = modes.forces(x) - modes.f0
    for i in range(int(rounds * steps) + 1):
        Q, V = modes.vecs.T @ (x * m), modes.vecs.T @ (v * m)
        a, b, c, d = *(dance["pair"].T @ (x * m)), *(dance["pair"].T @ (v * m) / w)
        energy = 0.5 * (V**2).sum() + 0.5 * (modes.w2 * Q**2).sum()
        out.append((i / steps, 0.5 * w**2 * (a * a + b * b + c * c + d * d) / energy,
                    2 * (a * d - b * c) / (a * a + b * b + c * c + d * d)))
        v = v + 0.5 * h * f / m**2
        x = x + h * v
        f = modes.forces(x) - modes.f0
        v = v + 0.5 * h * f / m**2
    return np.array(out)


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def plot(atoms, dance, peaks, title):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(9, 4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for i, j, k in itertools.product((0, 1), repeat=3):                                   # edges of the cell
        for axis in range(3):
            if not (i, j, k)[axis]:
                edge = np.array([(i, j, k), np.array((i, j, k)) + np.eye(3, dtype=int)[axis]]) @ atoms.cell.array
                ax.plot(*edge.T, color="0.8", lw=0.8)
    path = motion(atoms, dance["pair"], 0.6, 60)
    kinds = list(dict.fromkeys(atoms.get_chemical_symbols()))
    for i, (r, s) in enumerate(zip(atoms.positions, atoms.get_chemical_symbols())):
        loop, color = r + path[[*range(60), 0], i], f"C{kinds.index(s)}"
        ax.plot(*loop.T, color=color, lw=1.5, label=s if s not in atoms.get_chemical_symbols()[:i] else None)
        ax.scatter(*loop[0], color=color, s=25)
        if dance["share"][i] > 1e-3:
            n = dance["L"][i] / max(np.linalg.norm(dance["L"][i]), 1e-12)
            ax.quiver(*r, *n, length=0.9, color="0.4", lw=1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.legend(loc="upper left")
    ax.set_title(title, fontsize=10)
    bx = fig.add_subplot(1, 2, 2)
    if peaks:
        t = np.arange(len(peaks[1]) + 1) / len(peaks[1])
        for k, hkl in enumerate(peaks[0]):
            y = 100 * (peaks[1][:, k] - 1)
            bx.plot(t, [*y, y[0]], color=f"C{k}", label="(" + " ".join(map(str, hkl)) + ")")
        low, high = bx.get_ylim()
        bx.set_ylim(low, high + 0.2 * (high - low))
        bx.legend(title="Bragg peak", ncol=3, loc="upper center")
    bx.set(xlabel="Time (rounds)", ylabel="Intensity change (%), 0.01 Å motion", xlim=(0, 1))
    fig.tight_layout()
    fig.savefig("choreography.png", dpi=200)
    plt.close(fig)


def describe(atoms, modes, dance, hosts):
    """Lines of text for one dance."""
    symbols = np.array(atoms.get_chemical_symbols())
    L, share = dance["L"], dance["share"]
    back = sum(a[1] for a in dance["actions"])
    moving = {s: np.flatnonzero((symbols == s) & (share > 1e-3)) for s in dict.fromkeys(symbols)}
    lines = ["", f"Dance at {dance['thz'] * THZ_TO_CM:.1f} cm⁻¹ ({dance['thz']:.2f} THz)",
             f"  The motion keeps all {len(modes.ops)} operations of the crystal ({back} with time reversed); "
             f"its best snapshot keeps {dance['snapshot']}."]
    for s, idx in moving.items():
        if not len(idx):
            continue
        text = f"  {s}: {len(idx)} atoms, {100 * share[idx].sum():.0f} % of the motion, "
        round_ = dance["circle"][idx]
        text += ("perfect circles" if round_.min() > 0.999 else
                 f"ellipses (circularity {round_.min():.2f} to {round_.max():.2f})")
        if all(hosts[i][1] for i in idx):
            text += ", score " + "/".join(str(x) for x in sorted({hosts[i][0] for i in idx}))
        match = swarm_overlap(dance["pair"], idx)
        if match and match > 0.999:
            text += "; the four-satellite swarm of Boyle et al."
        lines.append(text)
    if any(h[1] and x > 1e-3 for h, x in zip(hosts, share)):
        lines.append("  Forwards: these atoms turn right-handed about [1 1 1], [1 -1 -1], [-1 1 -1] or [-1 -1 1].")
    group = magnetic_group(atoms, L)
    if group:
        lines.append(f"  The angular momenta cancel, with the pattern of magnetic space group {group}. If the crystal has "
                     "this magnetic order, symmetry lets the sense of the dance favour one of its two domains.")
    T = raman_map(dance["pair"], modes.ops)
    if T is None:
        lines.append("  Start: silent. Neither infrared light nor a Raman pulse reaches this mode directly.")
    else:
        p = two_pulses(T)
        fs = 1e3 / dance["thz"] / 6
        lines.append(f"  Start: two short laser pulses along z, {fs:.0f} fs apart (1/6 round), the first polarized "
                     f"along {'x' if p > 0.5 else 'y'}, the second along {'y' if p > 0.5 else 'x'}; "
                     f"{100 * max(p, 1 - p):.0f} % of the pair runs forwards. The other order runs it backwards.")
    return lines


def main():
    p = argparse.ArgumentParser(description="Vibrations of a cubic crystal whose motion has more symmetry than any "
                                            "snapshot: choreographic order.")
    p.add_argument("--poscar", default="POSCAR", help="Crystal structure (default: POSCAR).")
    p.add_argument("--model", default=MODEL, help=f"GRACE model (default: {MODEL}).")
    p.add_argument("--sites", action="store_true", help="List the sites of all cubic space groups that host the "
                                                        "dance, and stop. Needs no structure and no model.")
    p.add_argument("--lifetime", action="store_true", help="How many rounds each dance lasts (needs phonopy).")
    p.add_argument("--temperature", type=float, nargs="+", default=[0, 77, 300], metavar="K",
                   help="Temperatures for --lifetime (default: 0 77 300).")
    p.add_argument("--supercell", type=int, nargs=3, metavar="N", help="Supercell of the primitive cell for "
                                                                       "--lifetime (default: about 10 Å).")
    p.add_argument("--mesh", type=int, default=12, help="q points along each direction for --lifetime (default: 12).")
    p.add_argument("--strength", type=float, metavar="A", help="Also follow each dance for ten rounds with the "
                                                               "largest atom this many Å from its site.")
    p.add_argument("--no_relax", action="store_true", help="Use the structure as given.")
    args = p.parse_args()
    if args.sites:
        print("score  space group      site   atoms in the primitive cell")
        for number, symbol, site, order, n in cubic_sites():
            print(f"{order:5d}  {number:3d} {symbol:10s}  {site:>5s}  {n:3d}")
        sys.exit(0)
    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)
    if min(args.temperature) < 0:
        p.error("--temperature cannot be negative")
    if args.strength is not None and args.strength <= 0:
        p.error("--strength must be positive")
    if args.lifetime and not have_phonopy():
        print("Error: --lifetime needs phonopy: pip install phonopy"); sys.exit(1)
    try:
        atoms = primitive(read(args.poscar, format="vasp"))
    except ValueError as err:
        print(f"Error: {err}"); sys.exit(1)
    number = int(spglib.get_spacegroup((atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
                                       symprec=1e-3).split("(")[1].rstrip(")"))
    if number < 195:
        print(f"Space group {number} is not cubic. The dance needs threefold axes in four directions; a circular "
              "phonon of this crystal can carry a net rotation instead: see grace-chiral-phonons.")
        sys.exit(0)
    symbols = atoms.get_chemical_symbols()
    hosts = host_sites(operations(atoms), len(atoms))
    lines = [f"{atoms.get_chemical_formula()}, space group {number}; model {args.model}"]
    for s in dict.fromkeys(symbols):
        orders = sorted({h[0] for h, x in zip(hosts, symbols) if x == s and h[1]})
        lines.append(f"  {s}: " + (f"on a threefold axis, score {'/'.join(map(str, orders))}" if orders else
                                   "no site with the forced circular pattern"))

    ok = True
    calc = load_calculator(args.model)
    if not args.no_relax:
        given = atoms.get_volume()
        atoms, ok = relax(atoms, calc)
        change = 100 * ((atoms.get_volume() / given)**(1 / 3) - 1)
        lines.append(f"  The model changes the lattice constant by {change:+.1f} %")
        if abs(change) > 2:
            lines.append("WARNING: the model does not reproduce the given lattice constant. If that one is measured, do "
                         "not trust the frequencies, lifetimes and peak changes; the symmetry is not affected. Magnets "
                         "are a common case: the model knows nothing about spins")
    if not ok:
        lines.append("WARNING: the relaxation did not converge")
    modes = GammaModes(atoms, calc)
    if len(modes.thz) and modes.thz[0] < 0.3:
        print("\n".join(lines))
        print(f"Error: the lowest optical mode at Γ is at {modes.thz[0]:.2f} THz. The structure is unstable, or "
              "nearly, in this model."); sys.exit(1)
    found = dances(modes)
    straight = sum(len(s) == 2 for s in modes.sets) - len(found)
    if straight:
        lines.append(f"  {straight} doubly degenerate mode{'s' if straight > 1 else ''} in which the atoms move on lines and "
                     "do not circle: not listed")
    if not found:
        print("\n".join([*lines, "No atoms of this crystal circle in step at Γ."]))
        sys.exit(0)

    decay = None
    if args.lifetime:
        cells = args.supercell or default_supercell(atoms.cell.array)
        decay = Decay(modes, cells, args.mesh)
        if decay.lowest < -3:
            lines.append(f"WARNING: phonons down to {decay.lowest:.0f} cm⁻¹ (imaginary) away from Γ; the lifetimes are "
                         "unreliable")
    with open("choreography.dat", "w", encoding="utf-8") as f:
        f.write("# dance_THz  atom  element  share_of_motion  circularity  Lx  Ly  Lz (hbar per phonon)\n")
        for d in found:
            for i, s in enumerate(symbols):
                f.write(f"{d['thz']:9.4f} {i + 1:4d} {s:>3s} {d['share'][i]:9.5f} {d['circle'][i]:9.5f} "
                        + " ".join(f"{x:9.5f}" for x in d["L"][i]) + "\n")
    for d in found:
        lines += describe(atoms, modes, d, hosts)
        peaks = d["peaks"] = bragg_peaks(atoms, d["pair"])
        if peaks:
            names = ", ".join("(" + " ".join(map(str, h)) + ")" for h in peaks[0])
            size = 100 * np.abs(peaks[1] - 1).max()
            lines.append(f"  See: the Bragg peaks {names} change in turn, by up to {size:.2g} % for a motion of 0.01 Å, " +
                         ("a third of a round apart." if peaks[2] == 1 else
                          "twice per round: a second-order effect, four times larger at twice the motion."))
        if decay:
            c = decay.coupling(d["pair"])
            for T in args.temperature:
                w = sorted(decay.width(d["thz"], c, T, s) for s in (3.0, 6.0))
                r = [d["thz"] * THZ_TO_CM / np.pi / max(x, 1e-6) for x in w]
                lines.append(f"  Lasts at {T:g} K: " +
                             (f"{r[1]:.0f} to {r[0]:.0f} rounds (width {w[0]:.2g} to {w[1]:.2g} cm⁻¹)" if r[1] < 5000 else
                              "more than 5000 rounds from these processes; others will set the limit"))
        if args.strength:
            t = follow(modes, d, args.strength)
            lines.append(f"  At {args.strength:g} Å, ten rounds in one cell: at least {100 * t[:, 1].min():.0f} % of the "
                         f"motion stays in the dance, sense {t[:, 2].min():.2f} or more (1 = perfect).")
        frames = []
        for u in motion(atoms, d["pair"], 0.3):
            a = Atoms(symbols, positions=atoms.positions + u, cell=atoms.cell, pbc=True)
            frames.append(a)
        write(f"choreography_{d['thz'] * THZ_TO_CM:.0f}cm.xyz", frames, format="extxyz")
    top = [max((h[0] for h, s in zip(hosts, d["share"]) if h[1] and s > 1e-3), default=0) for d in found]
    best = found[max(range(len(found)), key=lambda k: (raman_map(found[k]["pair"], modes.ops) is not None, top[k]))]
    plot(atoms, best, best["peaks"], f"{atoms.get_chemical_formula()}, {best['thz'] * THZ_TO_CM:.0f} cm⁻¹")
    if decay:
        lines += ["", "The two widths belong to two smearings of the energy balance, 3 and 6 cm⁻¹. Defects, electrons, "
                      "spins and four-phonon terms are missing and shorten the dance; errors of the forces can go "
                      "either way. Compare with measured line widths."]
    text = "\n".join(lines)
    with open("choreography_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print("\nWritten: choreography_summary.txt, choreography.dat, choreography.png, choreography_*.xyz")


if __name__ == "__main__":
    main()
