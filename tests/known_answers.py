"""Tools against answers known beforehand; run by test_modules.py. Prints one line, right or WRONG, per check."""
import contextlib, io, numpy as np
from ase import Atoms
def check(name, f):
    try:
        with contextlib.redirect_stdout(io.StringIO()): ok = f()
    except Exception as e: ok = False; name += f"  ({type(e).__name__}: {str(e)[:60]})"
    print(f"{'right' if ok else 'WRONG':6}{name}")
from vasp_grace import dislocation as d
from vasp_grace.active_learning import CommitteeModel
from vasp_grace.condmat import moire
C = np.diag([200., 150, 120, 40, 50, 60]); C[0,1]=C[1,0]=70; C[0,2]=C[2,0]=60; C[1,2]=C[2,1]=50
def turned():      # line along x, normal along z: the new axes 1 2 3 are the old y z x
    p, v = [1, 2, 0], [1, 2, 0, 4, 5, 3]; xy = np.random.default_rng(0).normal(size=(50, 2)) * 5
    a = d.StrohAnisotropic(C, rotation=np.eye(3)[p]).displacement(xy, [2.5, 0, 0]); b = d.StrohAnisotropic(C[np.ix_(v, v)]).displacement(xy, [2.5, 0, 0])
    return np.allclose(a - a.mean(0), b - b.mean(0), atol=1e-6)
def mixed():       # the steps across the cut are the Burgers vector: length 1
    u = d.IsotropicVolterra(.3).compute(np.array([[-9., 1e-9], [-9., -1e-9]]), "mixed"); return abs(np.linalg.norm(u[0] - u[1]) - 1) < 1e-6
def layers(gamma, lattice, m, n):
    a = 2.46 if lattice == "hex" else 3.; g = np.radians(gamma); basis = [[0, 0, .5], [1/3, (2 if gamma == 120 else 1)/3, .5]] if lattice == "hex" else [[0, 0, .5]]
    mono = Atoms("C" * len(basis), scaled_positions=basis, cell=[[a, 0, 0], [a*np.cos(g), a*np.sin(g), 0], [0, 0, 20]], pbc=True)
    from ase.io import write; import os, sys, tempfile; os.chdir(tempfile.mkdtemp()); write("POSCAR", mono, format="vasp")
    sys.argv = f"grace-moire --m {m} --n {n} --lattice {lattice}".split(); moire.main()
    from ase.io import read; b = read("POSCAR_moire"); z = b.positions[:, 2]; near = lambda x: np.sort(x.get_all_distances(mic=True) + 99*np.eye(len(x)), axis=1)[:, :3]
    want = near(mono.repeat((4, 4, 1)))[0]; N = (m*m + n*n + (m*n if lattice == "hex" else 0)) * len(basis)
    return all(len(x) == N and np.allclose(near(x), want, atol=1e-3) for x in (b[z < z.mean()], b[z > z.mean()]))
def committee():   # two models with opposite forces of 1 eV/A: the spread is 1, not 0
    class M:
        def __init__(self, s): self.s = s
        def calculate(self, *a, **k): pass
        def get_potential_energy(self, *a, **k): return 0.
        def get_forces(self, atoms): return self.s * np.array([[1., 0, 0]])
    c = CommitteeModel.__new__(CommitteeModel); c.calcs, c.n = [M(1), M(-1)], 2; return abs(c.evaluate(Atoms("H"))["max_unc"] - 1) < 1e-9
check("grace-dislocation: elastic constants for a turned line or plane", turned)
check("grace-dislocation: length of a mixed Burgers vector", mixed)
for g, l, m, n in ((120, "hex", 2, 1), (120, "hex", 5, 6), (60, "hex", 3, 2), (90, "square", 3, 2)): check(f"grace-moire: every atom keeps its neighbours, {l} {g} deg ({m},{n})", lambda: layers(g, l, m, n))
check("grace-active-learning: models with opposite forces disagree", committee)
