"""Tools against answers known beforehand; run by test_modules.py. Prints one line, right or WRONG, per check."""
import contextlib
import io
import os
import re
import sys
import tempfile

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import BFGS

import vasp_grace.main as vasp
from vasp_grace import active_learning, dislocation, lihopping, montecarlo, qha
from vasp_grace.condmat import moire, phonon_berry, phonon_tools, topological_phonons, topology


def check(name, f, *args):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            ok = f(*args)
    except (Exception, SystemExit) as e:
        ok = False
        name += f"  ({type(e).__name__}: {str(e)[:80]})"
    print(f"{'right' if ok else 'WRONG':6}{name}")


def command(tool, line, **files):
    """Run a command in a new folder and return what it printed."""
    os.chdir(tempfile.mkdtemp())
    for name, content in files.items():
        write(name, content, format="vasp-xdatcar" if name == "XDATCAR" else "vasp")
    sys.argv = line.split()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        tool.main()
    return out.getvalue()


class Potential(Calculator):
    """Energy and forces from a function of the positions."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, function):
        super().__init__()
        self.function = function

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = dict(zip(("energy", "forces"), self.function(atoms)))


# ── grace-dislocation ─────────────────────────────────────────────────────────

C = np.diag([200., 150, 120, 40, 50, 60])
C[0, 1] = C[1, 0] = 70
C[0, 2] = C[2, 0] = 60
C[1, 2] = C[2, 1] = 50


def turned():
    # line along x, normal along z: the new axes 1 2 3 are the old y z x
    p, v = [1, 2, 0], [1, 2, 0, 4, 5, 3]
    xy = np.random.default_rng(0).normal(size=(50, 2)) * 5
    a = dislocation.StrohAnisotropic(C, rotation=np.eye(3)[p]).displacement(xy, [2.5, 0, 0])
    b = dislocation.StrohAnisotropic(C[np.ix_(v, v)]).displacement(xy, [2.5, 0, 0])
    return np.allclose(a - a.mean(0), b - b.mean(0), atol=1e-6)


def mixed():
    # the step across the cut is the Burgers vector: length 1
    u = dislocation.IsotropicVolterra(.3).compute(np.array([[-9., 1e-9], [-9., -1e-9]]), "mixed")
    return abs(np.linalg.norm(u[0] - u[1]) - 1) < 1e-6


check("grace-dislocation: elastic constants for a turned line or plane", turned)
check("grace-dislocation: length of a mixed Burgers vector", mixed)


# ── grace-moire ───────────────────────────────────────────────────────────────

def layer(lattice, gamma):
    a, g = 2.46 if lattice == "hex" else 3., np.radians(gamma)
    basis = [[0, 0, .5], [1/3, (2 if gamma == 120 else 1)/3, .5]] if lattice == "hex" else [[0, 0, .5]]
    cell = [[a, 0, 0], [a * np.cos(g), a * np.sin(g), 0], [0, 0, 20]]
    return Atoms("C" * len(basis), scaled_positions=basis, cell=cell, pbc=True)


def neighbours(gamma, lattice, m, n):
    mono = layer(lattice, gamma)
    command(moire, f"grace-moire --m {m} --n {n} --lattice {lattice}", POSCAR=mono)
    b = read("POSCAR_moire")
    z = b.positions[:, 2]

    def near(x):
        return np.sort(x.get_all_distances(mic=True) + 99 * np.eye(len(x)), axis=1)[:, :3]
    want = near(mono.repeat((4, 4, 1)))[0]
    N = (m * m + n * n + (m * n if lattice == "hex" else 0)) * len(mono)
    return all(len(x) == N and np.allclose(near(x), want, atol=1e-3) for x in (b[z < z.mean()], b[z > z.mean()]))


def stacking():
    # two layers that are not turned, one shifted: every atom has the same, known stacking
    shifts = {60: dict(AA=(0, 0), AB=(1/3, 1/3), SP=(.5, 0)), 120: dict(AA=(0, 0), AB=(2/3, 1/3), SP=(.5, .5)),
              90: dict(AA=(0, 0), AB=(.5, .5), SP=(0, .5))}
    for gamma, known in shifts.items():
        mono = layer("square" if gamma == 90 else "hex", gamma)
        for name, shift in known.items():
            low = mono.repeat((3, 3, 1))
            top = low.copy()
            top.positions += [*(np.array(shift) @ mono.cell.array[:2, :2]), 3.35]
            if {x[2] for x in moire.analyse_stacking(low + top, len(low), mono.cell.array)} != {name}:
                return False
    return True


for g, l, m, n in ((120, "hex", 2, 1), (120, "hex", 5, 6), (60, "hex", 3, 2), (90, "square", 3, 2)):
    check(f"grace-moire: every atom keeps its neighbours, {l} {g} deg ({m},{n})", neighbours, g, l, m, n)
check("grace-moire: AA, AB and SP of layers with a known shift", stacking)


# ── grace-active-learning ─────────────────────────────────────────────────────

class Model:
    def __init__(self, s):
        self.s = s

    def calculate(self, *a, **k):
        pass

    def get_potential_energy(self, *a, **k):
        return 0.

    def get_forces(self, atoms):
        return self.s * np.ones((len(atoms), 3)) / np.sqrt(3)


def committee(scale=1):
    c = active_learning.CommitteeModel.__new__(active_learning.CommitteeModel)
    c.calcs, c.n = [Model(scale), Model(-scale)], 2
    return c


def frame_number():
    # every third frame is read: the fourth structure is frame 9 of the file
    os.chdir(tempfile.mkdtemp())
    rows = active_learning.screen_structures([Atoms("H", cell=[9] * 3)] * 4, committee(), 0.5, stride=3)
    return [r["index"] for r in rows] == [0, 3, 6, 9]


# two models with opposite forces of 1 eV/A: the spread is 1, not 0
check("grace-active-learning: models with opposite forces disagree",
      lambda: abs(committee().evaluate(Atoms("H"))["max_unc"] - 1) < 1e-9)
check("grace-active-learning: number of a frame when frames are skipped", frame_number)


# ── grace-mc ──────────────────────────────────────────────────────────────────

def equipartition():
    # one atom on a spring in three directions: mean energy 3/2 kT
    spring = Potential(lambda a: (float(((a.positions - 5)**2).sum()), -2 * (a.positions - 5)))
    mc = montecarlo.MetropolisMC(Atoms("H", positions=[[5] * 3], cell=[10] * 3, pbc=True), spring, 1000, max_disp=0.5, seed=1)
    e = []
    for _ in range(12000):
        mc._attempt_displacement()
        e.append(mc.energy)
    return abs(np.mean(e) / (1.5 * 1000 * units.kB) - 1) < 0.08


def occupation():
    # H and He trade places between two sites that differ by 0.05 eV: ratio exp(-0.05 / kT)
    site = Potential(lambda a: (0.05 * (a.positions[a.numbers == 1, 0] > 5).sum(), np.zeros((2, 3))))
    a = Atoms("HHe", positions=[[2, 5, 5], [8, 5, 5]], cell=[10] * 3, pbc=True)
    mc = montecarlo.MetropolisMC(a, site, 600, swap_species=["H", "He"], seed=1)
    high = []
    for _ in range(12000):
        mc._attempt_swap()
        high.append(mc.energy > 0.02)
    ratio = np.mean(high) / (1 - np.mean(high))
    return abs(ratio / np.exp(-0.05 / (600 * units.kB)) - 1) < 0.1


def held():
    a = Atoms("H4", positions=np.arange(12).reshape(4, 3) * 0.7, cell=[10] * 3, pbc=True)
    a.set_constraint(FixAtoms([0, 2]))
    mc = montecarlo.MetropolisMC(a, Potential(lambda a: (0., np.zeros((4, 3)))), 300, seed=1)
    for _ in range(200):
        mc._attempt_displacement()
    moved = np.abs(mc.atoms.positions - a.positions).max(axis=1) > 1e-9
    try:
        montecarlo.MetropolisMC(a, None, 300, swap_species=["H", "Li"])
    except ValueError:
        return moved.tolist() == [False, True, False, True]
    return False


check("grace-mc: mean energy 3/2 kT of an atom on a spring", equipartition)
check("grace-mc: occupation of two sites from exchanges", occupation)
check("grace-mc: atoms held by Selective dynamics stay; an element that is missing is refused", held)


# ── grace-lihopping ───────────────────────────────────────────────────────────

def hop():
    # an ion stays off its site by 0.5 A and jumps to the site 5 A away in frame 20 of the file
    sites = Atoms("LiS", positions=[[0, 0, 0], [5, 5, 5]], cell=[10] * 3, pbc=True)
    sites += Atoms("Li", positions=[[5, 0, 0]])
    path = []
    for f in range(40):
        a = sites.copy()
        a.positions[0] = [0.5 if f < 20 else 5.5, 0, 0]
        a.positions[2] = [5, 0, 5] if f < 20 else [0, 0, 5]
        path.append(a)
    ref = Atoms("Li4S", positions=[[0, 0, 0], [5, 0, 0], [5, 0, 5], [0, 0, 5], [5, 5, 5]], cell=[10] * 3, pbc=True)
    command(lihopping, "grace-lihopping --timestep 10 --stride 4", POSCAR=ref, XDATCAR=path)
    rows = [line.split() for line in open("hop_events.dat") if not line.lstrip().startswith("#")]
    return sorted((int(r[0]), float(r[-1])) for r in rows) == [(20, 5.0), (20, 5.0)]


check("grace-lihopping: frame and length of a jump", hop)


# ── grace-topology ────────────────────────────────────────────────────────────

def betti(atoms, r, options=""):
    """Numbers of pieces, rings and hollows at the distance r, from the written curves."""
    text = command(topology, f"grace-topology --poscar POSCAR --rmin 0.5 --rmax 4.5 --npoints 401 {options}", POSCAR=atoms)
    if "gudhi" not in text.lower():
        raise RuntimeError("gudhi is needed")
    d = np.loadtxt("betti_curves.dat")
    return d[np.argmin(np.abs(d[:, 0] - r)), 1:4].round().astype(int).tolist()


def ring(shift):
    t = np.radians(60 * np.arange(6))
    a = Atoms("C6", positions=np.c_[2 * np.cos(t) + shift, 2 * np.sin(t) + 6, 6 + 0 * t], cell=[12] * 3, pbc=True)
    a.wrap()
    return a


def rings():
    # six atoms, 2 A apart: single atoms, then one ring, whole or cut by the edge of the cell
    whole, cut = ring(6), ring(0)
    return (betti(whole, 1.95) == [6, 0, 0] and betti(whole, 2.05) == [1, 1, 0]
            and betti(whole, 1.95, "--pbc") == [6, 0, 0] and betti(whole, 2.05, "--pbc") == [1, 1, 0]
            and betti(cut, 2.05, "--pbc") == [1, 1, 0] and betti(cut, 2.05)[1] == 0)


def hollow():
    # octahedron, neighbours 2.83 A apart, opposite corners 4 A
    a = Atoms("C6", positions=2 * np.vstack([np.eye(3), -np.eye(3)]) + 6, cell=[12] * 3, pbc=True)
    return [betti(a, 3.3, x) for x in ("", "--pbc")] == [[1, 0, 1]] * 2 and betti(a, 4.2, "--pbc") == [1, 0, 0]


check("grace-topology: a ring of six atoms, also across the edge of the cell", rings)
check("grace-topology: the hollow of an octahedron", hollow)


# ── grace-phonon-berry, grace-topo-phonons ────────────────────────────────────

class Chain:
    """Two equal atoms per cell, spring k1 inside the cell and k2 to the next one, for x, y and z apart."""
    atoms = Atoms("H2", scaled_positions=[[.3, 0, 0], [.7, 0, 0]], cell=[4, 7, 9], pbc=True)

    def __init__(self, k1, k2):
        self.k = k1, k2

    def dynamical_matrix(self, q):
        h = -(self.k[0] + self.k[1] * np.exp(-2j * np.pi * q[0]))
        one = np.array([[sum(self.k), h], [np.conj(h), sum(self.k)]])
        return np.kron(one, np.eye(3)) + np.kron(np.eye(2), np.diag([1, 20, 60]))


def zak(k1, k2, origin=(0.5, 0, 0)):
    q, G = phonon_berry.build_bz_path(Chain.atoms, "GXG", 41)
    return np.abs(phonon_berry.compute_zak_phases(Chain(k1, k2), q, G, Chain.atoms.get_scaled_positions(), origin)[1])


def chain():
    # phase 0 if the strong spring sits on the origin, pi if the weak one does
    return (np.allclose(zak(2, 1), 0, atol=1e-6) and np.allclose(zak(1, 2), np.pi, atol=1e-6)
            and np.allclose(zak(2, 1, (0, 0, 0)), np.pi, atol=1e-6))


def crossing():
    # two straight bands that cross between two points of the path, and two that turn away from each other
    x = np.linspace(0, 1, 20)
    true = np.sort(np.c_[1 + 10 * x, 11 - 10 * x], axis=1)
    vec = np.array([np.eye(2) if t < 0.5 else np.eye(2)[::-1] for t in x])
    split = np.c_[6 - np.hypot(10 * (x - .5), 1), 6 + np.hypot(10 * (x - .5), 1)]
    angle = 0.5 * np.arctan2(1, 10 * (x - .5))
    turn = np.array([[[np.sin(a), -np.cos(a)], [np.cos(a), np.sin(a)]] for a in angle])
    found = topological_phonons.detect_crossings(true, x, 0.1, vec)
    # two bands that stay together all the way count once
    pair = topological_phonons.detect_crossings(np.c_[x, x], x, 0.1, np.array([np.eye(2)] * 20))
    return ([c["type"] for c in found] == ["inversion"] and [c["type"] for c in pair] == ["degeneracy"]
            and not topological_phonons.detect_crossings(split, x, 0.1, turn))


def conventional_cell():
    # fcc copper as one atom and as the cube of four: the same crystal, so the same heat capacity per
    # atom, 3k when hot, and the vibrations of the cube at X are among those of the small cell
    os.chdir(tempfile.mkdtemp())
    one, four = bulk("Cu", a=3.6), bulk("Cu", a=3.6, cubic=True)
    heat = [qha.Vibrations(a, EMT(), n, 20.).cv(2000) / len(a) / units.kB for a, n in ((one, (4, 4, 4)), (four, (2, 2, 2)))]
    ph = phonon_tools.phonopy_phonons(four, EMT(), (2, 2, 2), save=None)
    ase = phonon_tools.ase_phonons(four, EMT(), (2, 2, 2), 0.01)
    nu, want = (phonon_tools.eigensystem(p, [0.5, 0, 0])[0] for p in (ph, ase))
    return np.allclose(heat, 3, atol=0.02) and len(nu) == 12 and np.allclose(nu, want, atol=0.05)


check("grace-qha, phonon topology: a conventional cell gives the same crystal as the primitive one", conventional_cell)
check("grace-phonon-berry: Zak phase of a chain with two springs", chain)
check("grace-topo-phonons: bands that cross between two points of the path", crossing)


# ── vasp-grace ────────────────────────────────────────────────────────────────

vasp.load_calculator = lambda *args, **kw: EMT()


def relaxed(a):
    from ase.filters import FrechetCellFilter
    a.calc = EMT()
    BFGS(FrechetCellFilter(a), logfile=None).run(fmax=1e-4, steps=300)
    a.calc = None
    return a


def constant(a, i, j, d=0.004):
    """C_ii from the energy alone, GPa."""
    e = []
    for h in (-d, 0, d):
        s = np.zeros((3, 3))
        s[i, j] += h / 2
        s[j, i] += h / 2
        b = a.copy()
        b.calc = EMT()
        b.set_cell(a.cell.array @ (np.eye(3) + s), scale_atoms=True)
        BFGS(b, logfile=None).run(fmax=1e-4, steps=200)
        e.append(b.get_potential_energy())
    return (e[0] - 2 * e[1] + e[2]) / d**2 / a.get_volume() / units.GPa


def elastic(a):
    """Every C_ii from stresses against the curvature of the energy, and the written file against both."""
    C = vasp.elastic_tensor(a, EMT())[0] / units.GPa
    want = [constant(a, *v) for v in vasp.VOIGT]
    return np.allclose(np.diag(C), want, atol=1.5) and min(want) > 5 and C


def tetragonal():
    a = relaxed(Atoms("CuAu", scaled_positions=[[0, 0, 0], [.5, .5, .5]], cell=[2.75, 2.75, 3.6], pbc=True))
    C = elastic(a)
    a.write("POSCAR", format="vasp")
    with open("INCAR", "w") as f:
        f.write("GRACE_MODEL = X\nIBRION = 6\nISIF = 3\nNSW = 1\nEDIFFG = -0.001\n")
    vasp.main()
    return np.allclose(dislocation.parse_elastic_file("ELASTIC_Cij_GPa.dat"), C, atol=1.0) and C[3, 3] > 50


def turned_cell():
    # the same copper placed at an angle: other constants along x y z, the same crystal
    a = relaxed(bulk("Cu"))
    b = a.copy()
    b.rotate(35, (1, 2, 3), rotate_cell=True)
    C, D = elastic(a), elastic(b)
    R = np.linalg.lstsq(a.cell.array, b.cell.array, rcond=None)[0].T
    full = dislocation.rotate_elastic_tensor(dislocation.voigt_to_full(C), R)
    return np.allclose(np.array([[full[i + j] for j in vasp.VOIGT] for i in vasp.VOIGT]), D, atol=1.0) and np.abs(C - D).max() > 5


def relaxation(steps):
    a = bulk("Cu", cubic=True)
    a.positions[0] += [0.3, 0.1, 0]
    a.write("POSCAR", format="vasp")
    with open("INCAR", "w") as f:
        f.write(f"GRACE_MODEL = X\nIBRION = 2\nISIF = 2\nNSW = {steps}\nEDIFFG = -0.01\nLORBIT = 11\n")
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        vasp.main()
    rows = [re.findall(r"= *(\S+)", line) for line in open("OSZICAR")]
    return text.getvalue(), np.array([[float(r[0]), float(r[2])] for r in rows if len(r) >= 3])


def outcome():
    # NSW too small: said so. d E is the change of the energy. Tags without a meaning here are named.
    short, long = relaxation(2), relaxation(100)
    F, dE = long[1].T
    return ("not converged" in short[0].lower() and "not converged" not in long[0].lower()
            and np.allclose(dE[1:], np.diff(F), atol=1e-5) and np.abs(dE).max() > 1e-3 and "LORBIT" in long[0])


def job(atoms, incar):
    atoms.write("POSCAR", format="vasp")
    with open("INCAR", "w") as f:
        f.write("GRACE_MODEL = X\n" + incar)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        vasp.main()
    return text.getvalue()


def temperature():
    # a crystal that starts from its perfect sites shares its heat with the bonds: half the temperature
    # is left at constant energy, and the output says so. With a thermostat it is the one asked for.
    np.random.seed(1)
    reached, start, warned = [], [], []
    for k in (0, 2):
        said = job(bulk("Cu", cubic=True) * 3, f"IBRION = 0\nISIF = 2\nMDALGO = {k}\nNSW = 300\nPOTIM = 4\nTEBEG = 400\n")
        reached.append(float(re.search(r"second half: (\d+) K", said).group(1)))
        start.append(float(open("OSZICAR").readline().split("T=")[1].split()[0]))
        warned.append("Warning" in said)
    return abs(reached[0] / start[0] - 0.5) < 0.03 and abs(reached[1] - 400) < 15 and warned == [True, False]


def states_and_volume():
    # the density of states holds three vibrations per atom; ISIF = 4 keeps the volume and removes the shear
    job(bulk("Cu"), "IBRION = 6\nISIF = 2\nPHON_DOS = 1\nPHON_SIGMA = 0.0005\n")
    E, g = np.loadtxt("phonon_dos.dat").T
    a = bulk("Cu", a=3.7, cubic=True)
    a.set_cell(a.cell.array * np.array([[1.04], [0.99], [0.98]]), scale_atoms=True)
    job(a, "IBRION = 2\nISIF = 4\nNSW = 300\nEDIFFG = -0.001\n")
    b = read("CONTCAR")
    return (abs(((g[1:] + g[:-1]) / 2 * np.diff(E)).sum() - 3) < 0.01 and abs(b.get_volume() - a.get_volume()) < 1e-4
            and np.ptp(b.cell.lengths()) < 0.01)


os.chdir(tempfile.mkdtemp())
sys.argv = ["vasp-grace"]
check("vasp-grace: temperature that an MD run reaches", temperature)
check("vasp-grace: density of states, relaxation at fixed volume", states_and_volume)
check("vasp-grace: all elastic constants of a tetragonal crystal", tetragonal)
check("vasp-grace: elastic constants of a crystal placed at an angle", turned_cell)
check("vasp-grace: relaxation that stops too early, energy change per step, tags that are not used", outcome)
