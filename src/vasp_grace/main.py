#!/usr/bin/env python3
"""
vasp_grace.py

A standalone Python script to use GRACE Machine Learning Potentials
as a drop-in replacement for VASP. It supports:

- Single Point calculations
- Geometry Optimizations
- Molecular Dynamics
- Finite-displacement phonons (ASE backend) triggered by standard VASP tags:
    IBRION = 5 or 6

Design choice for phonons in this version:
- No new custom INCAR tags are introduced.
- The supplied POSCAR is the unit cell. It is repeated 3x3x3 for the
  displacements, so do not supply a supercell.
- IBRION=5 and IBRION=6 are treated identically in the ASE backend.
- NFREE=2 is the supported mode; other values warn and fall back conceptually
  to the ASE central-difference workflow.
"""

import os, warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

import sys
import argparse
import numpy as np
from itertools import groupby
import matplotlib.pyplot as plt

from ase import units
from ase.io import read, write
from ase.optimize import BFGS, LBFGS, FIRE2
from ase.filters import FrechetCellFilter

# Molecular Dynamics
from ase.md.verlet import VelocityVerlet
from ase.md.langevin import Langevin
from ase.md.andersen import Andersen
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
from ase.md.nose_hoover_chain import MTKNPT

# GRACE / TensorPotential
try:
    from .calculator import load_calculator, DEFAULT_MODEL
    from .condmat.phonon_tools import ase_phonons
    from .dislocation import rotate_elastic_tensor, voigt_to_full
except ImportError:  # run as a plain script: python main.py
    from calculator import load_calculator, DEFAULT_MODEL
    from condmat.phonon_tools import ase_phonons
    from dislocation import rotate_elastic_tensor, voigt_to_full


# ==========================================
# 1. Helpers
# ==========================================

def parse_bool(val):
    """Parse VASP-like booleans."""
    word = str(val).strip().upper().strip(".")
    if word in {"T", "TRUE", "1", "YES", "Y"}:
        return True
    if word in {"F", "FALSE", "0", "NO", "N"}:
        return False
    raise ValueError(val)

def safe_get_stress(atoms):
    """Stress, or zeros for a potential that has none."""
    try:
        return atoms.get_stress(voigt=True)
    except NotImplementedError:
        return np.zeros(6)

def generate_dummy_potcar(atoms):
    """Generate a dummy POTCAR to prevent downstream VASP parsers from failing."""
    if not os.path.exists("POTCAR"):
        symbols = list(dict.fromkeys(atoms.get_chemical_symbols()))
        with open("POTCAR", "w") as f:
            for elem in symbols:
                f.write(f" PAW_PBE {elem}\n")

def parse_mesh_file(filepath):
    """
    Try to parse a simple VASP-style uniform mesh from QPOINTS/KPOINTS.

    Supported format example:
        comment
        0
        Gamma
        20 20 20
        0 0 0

    Returns (nx, ny, nz) or None.
    """
    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) < 4:
            return None

        mode = lines[2].lower()
        if "gamma" in mode or "monkhorst" in mode or "auto" in mode:
            parts = lines[3].split()
            if len(parts) >= 3:
                mesh = tuple(int(float(x)) for x in parts[:3])
                if all(m > 0 for m in mesh):
                    return mesh
    except Exception:
        pass

    return None

def write_simple_phonon_outcar(atoms, energy, gamma_energies_eV):
    """
    Write a simple OUTCAR-like phonon section containing Gamma frequencies.
    """
    ev_to_thz = 241.79893
    ev_to_cm1 = 8065.54429

    with open("OUTCAR", "w") as f:
        f.write("--------------------------------------------------------------------------------\n")
        f.write(" ASE/GRACE finite-displacement phonon calculation (VASP-like wrapper)\n")
        f.write("--------------------------------------------------------------------------------\n")
        f.write(f"  free  energy   TOTEN  = {energy:18.8f} eV\n\n")
        f.write(" Eigenvectors and eigenvalues of the dynamical matrix\n")
        f.write(" ----------------------------------------------------\n")
        f.write("  mode    energy (eV)        freq (THz)        freq (cm-1)\n")
        f.write(" ---------------------------------------------------------\n")

        gamma_energies_eV = np.array(gamma_energies_eV, dtype=float).ravel()
        for i, e in enumerate(gamma_energies_eV, start=1):
            if e >= 0:
                thz = e * ev_to_thz
                cm1 = e * ev_to_cm1
                f.write(f" {i:5d}   {e:14.8f}   {thz:14.6f}   {cm1:14.6f}\n")
            else:
                thz = abs(e) * ev_to_thz
                cm1 = abs(e) * ev_to_cm1
                f.write(f" {i:5d}   {e:14.8f}   f/i={thz:10.6f}   f/i={cm1:10.6f}\n")

        f.write("\n")

    write("CONTCAR", atoms, format="vasp")

def write_total_dos_file(dos, filename="phonon_dos.dat"):
    """Write DOS data to a text file."""
    energies = np.array(dos.get_energies(), dtype=float)
    weights = np.array(dos.get_weights(), dtype=float)

    with open(filename, "w") as f:
        f.write("# Energy(eV)    DOS\n")
        for e, w in zip(energies, weights):
            f.write(f"{e:16.8e} {w:16.8e}\n")

def make_band_plot(bs, filename="phonon_band.png"):
    """Plot and save phonon band structure if matplotlib is available."""
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    energies = np.array(bs.energies)      # imaginary modes are negative
    bs.plot(ax=ax, emin=min(0.0, 1.05 * energies.min()), emax=1.05 * energies.max())
    ax.set_title("Phonon band structure")
    fig.tight_layout()
    fig.savefig(filename, dpi=400)
    plt.close(fig)

def make_dos_plot(dos, filename="phonon_dos.png"):
    """Plot and save DOS if matplotlib is available."""
    energies = np.array(dos.get_energies(), dtype=float)
    weights = np.array(dos.get_weights(), dtype=float)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    ax.plot(energies, weights)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("DOS")
    ax.set_title("Phonon DOS")
    fig.tight_layout()
    fig.savefig(filename, dpi=400)
    plt.close(fig)


# ==========================================
# 2. Output Formatting (Mock VASP Files)
# ==========================================

def format_outcar_block(atoms, energy, forces, stress_voigt, step):
    """Format a single iteration block for the OUTCAR file mimicking VASP style."""
    # VASP prints minus the stress: a compressed crystal has positive values
    eV_to_kB = 1602.1766208
    s_xx, s_yy, s_zz, s_yz, s_xz, s_xy = -stress_voigt * eV_to_kB

    lines = [
        "--------------------------------------------------------------------------------",
        f" STEP {step}",
        "--------------------------------------------------------------------------------",
        "  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)",
        "  ---------------------------------------------------",
        f"  free  energy   TOTEN  = {energy:18.8f} eV\n",
        " POSITION                                       TOTAL-FORCE (eV/Angst)",
        " -----------------------------------------------------------------------------------"
    ]

    for pos, force in zip(atoms.positions, forces):
        lines.append(
            f" {pos[0]:12.5f} {pos[1]:12.5f} {pos[2]:12.5f}    "
            f"{force[0]:12.5f} {force[1]:12.5f} {force[2]:12.5f}"
        )

    lines.append(" -----------------------------------------------------------------------------------\n")
    lines.append("  FORCE on cell =-STRESS in cart. coord.  units (eV):")
    lines.append("  Direction    XX          YY          ZZ          XY          YZ          ZX")
    lines.append("  --------------------------------------------------------------------------------------")
    lines.append(
        f"  in kB     {s_xx:10.5f}  {s_yy:10.5f}  {s_zz:10.5f}  "
        f"{s_xy:10.5f}  {s_yz:10.5f}  {s_xz:10.5f}\n"
    )

    return "\n".join(lines) + "\n"

class VaspWriterObserver:
    """Observer attached to ASE optimizers/MD to write VASP-like output iteratively."""
    def __init__(self, atoms, is_md=False):
        self.atoms = atoms
        self.step = 1
        self.last_energy = None
        self.is_md = is_md
        self.temperatures = []

        open("OSZICAR", "w").close()
        open("OUTCAR", "w").close()

        open("XDATCAR", "w").close()
        self.cell_written = None

    def _write_cell(self):
        with open("XDATCAR", "a") as f:
            f.write("System from vasp-grace\n")
            f.write("  1.00000000000000\n")

            for row in self.atoms.get_cell():
                f.write(f"    {row[0]:12.8f}  {row[1]:12.8f}  {row[2]:12.8f}\n")

            symbols = self.atoms.get_chemical_symbols()
            grouped = [(k, len(list(g))) for k, g in groupby(symbols)]

            f.write("  " + "  ".join([g[0] for g in grouped]) + "\n")
            f.write("  " + "  ".join([str(g[1]) for g in grouped]) + "\n")

    def _append_xdatcar(self):
        # Like VASP, repeat the cell whenever it has changed
        cell = self.atoms.cell.array.copy()
        if self.cell_written is None or not np.array_equal(cell, self.cell_written):
            self._write_cell()
            self.cell_written = cell

        with open("XDATCAR", "a") as f:
            f.write(f"Direct configuration={self.step:8d}\n")
            scaled_positions = self.atoms.get_scaled_positions(wrap=False)
            for pos in scaled_positions:
                f.write(f"  {pos[0]:12.8f}  {pos[1]:12.8f}  {pos[2]:12.8f}\n")

    def __call__(self):
        energy = self.atoms.get_potential_energy()
        forces = self.atoms.get_forces()
        stress = safe_get_stress(self.atoms)

        with open("OSZICAR", "a") as f:
            if self.is_md:
                temp = self.atoms.get_temperature()
                self.temperatures.append(temp)
                kin_e = self.atoms.get_kinetic_energy()
                tot_e = energy + kin_e
                f.write(
                    f"   {self.step:4d} T= {temp:8.2f} E= {tot_e:15.8E} "
                    f"F= {energy:15.8E} EK= {kin_e:15.8E}\n"
                )
            else:
                change = energy - (energy if self.last_energy is None else self.last_energy)
                self.last_energy = energy
                f.write(
                    f"   {self.step:4d} F= {energy:15.8E} E0= {energy:15.8E}  d E ={change:15.8E}\n"
                )

        with open("OUTCAR", "a") as f:
            f.write(format_outcar_block(self.atoms, energy, forces, stress, self.step))

        write("CONTCAR", self.atoms, format="vasp")
        self._append_xdatcar()
        self.step += 1

def write_vasp_single_point(atoms, energy, forces, stress_voigt):
    """Handle static output files for single-point calculations."""
    with open("OSZICAR", "w") as f:
        f.write(f"   1 F= {energy:15.8E} E0= {energy:15.8E}  d E ={0.0:15.8E}\n")

    with open("OUTCAR", "w") as f:
        f.write(format_outcar_block(atoms, energy, forces, stress_voigt, 1))

    write("CONTCAR", atoms, format="vasp")


# ==========================================
# 3. INCAR Parsing
# ==========================================

def parse_incar(filepath="INCAR"):
    """
    Read standard INCAR parameters plus GRACE_MODEL.
    Phonon logic uses only original VASP phonon tags:
    IBRION, NFREE, POTIM, LPHON_DISPERSION, PHON_DOS, PHON_NEDOS, PHON_SIGMA.
    """
    params = {
        # Basic run control
        "IBRION": -1,
        "NSW": 0,
        "ISIF": 3,
        "EDIFFG": -0.01,

        # GRACE model
        "GRACE_MODEL": DEFAULT_MODEL,

        # MD / ionic params
        "POTIM": None,
        "TEBEG": 300.0,
        "MDALGO": 0,

        # VASP phonon-style tags
        "NFREE": 2,
        "LPHON_DISPERSION": False,
        "PHON_DOS": 0,
        "PHON_NEDOS": 1000,
        "PHON_SIGMA": 0.001,
        "PHON_NWRITE": 0,
        "LEPSILON": False,
        "LCALCEPS": False,
        "ISYM": 0,
    }

    ignored = []
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            for line in f:
                line = line.split("#")[0].split("!")[0]
                for part in line.split(";"):                # NSW = 100 ; ISIF = 2
                    key, equals, val = part.partition("=")
                    key, val = key.strip().upper(), val.strip()
                    if not equals:
                        continue
                    if key not in params:
                        ignored.append(key)
                        continue

                    default = params[key]
                    word = val.split()[0] if val else ""    # NSW = 100 steps
                    try:
                        if isinstance(default, bool):
                            params[key] = parse_bool(word)
                        elif isinstance(default, int):
                            params[key] = int(word)
                        elif isinstance(default, float) or default is None:
                            params[key] = float(word)
                        elif val:
                            params[key] = val
                    except ValueError:
                        print(f"Warning: {filepath}: cannot read '{part.strip()}'. "
                              f"Using {key} = {default}.")
    if ignored:
        print(f"Not used by vasp-grace: {', '.join(dict.fromkeys(ignored))}")

    return params


VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def elastic_tensor(atoms, calc, strain=0.005, fmax=0.002, steps=200):
    """
    All elastic constants from stresses, for any symmetry and any orientation of the cell.

    The cell is strained by ± `strain` in each of the six Voigt directions, the atoms
    relax, and C_ij = dσ_i/dε_j. The axes are x, y and z of the input.

    Returns C (6x6, eV/Å³) averaged over the symmetry operations of the crystal, the
    largest change through this average (a measure of the noise), and the number of
    strained cells whose atoms did not relax to `fmax`.
    """
    import spglib

    C, unrelaxed = np.zeros((6, 6)), 0
    for k, (i, j) in enumerate(VOIGT):
        stress = []
        for sign in (1, -1):
            e = np.zeros((3, 3))
            e[i, j] += sign * strain / 2
            e[j, i] += sign * strain / 2
            s = atoms.copy()
            s.calc = calc
            s.set_cell(atoms.cell.array @ (np.eye(3) + e), scale_atoms=True)
            unrelaxed += not BFGS(s, logfile=None).run(fmax=fmax, steps=steps)
            stress.append(s.get_stress(voigt=True))
        C[:, k] = (stress[0] - stress[1]) / (2 * strain)
        print(f"  strain {k + 1}/6 done")

    full = voigt_to_full((C + C.T) / 2)
    cell = atoms.cell.array
    sym = spglib.get_symmetry((cell, atoms.get_scaled_positions(), atoms.numbers), symprec=1e-3)
    turns = {r.tobytes(): cell.T @ r @ np.linalg.inv(cell.T) for r in sym["rotations"]}
    full = np.mean([rotate_elastic_tensor(full, R) for R in turns.values()], axis=0)
    averaged = np.array([[full[a + b] for b in VOIGT] for a in VOIGT])
    return averaged, np.abs(averaged - C).max(), unrelaxed


def run_elastic_tensor(atoms, incar):
    """
    Elastic constants after a phonon run (IBRION = 5 or 6 with ISIF >= 3).
    The structure should be relaxed before, as in VASP.
    """
    print("\n--- Elastic constants (ISIF >= 3 together with IBRION = 5/6) ---")
    cryst = atoms.copy()
    calc = load_calculator(incar["GRACE_MODEL"])
    cryst.calc = calc

    pressure = np.max(np.abs(cryst.get_stress(voigt=True))) / units.GPa
    print(f"Largest stress of the starting cell = {pressure:.4f} GPa")
    if pressure > 1.0:
        print("Warning: the starting cell is not free of stress. Relax it first.")

    ediffg = incar["EDIFFG"]
    fmax = min(abs(ediffg), 0.002) if ediffg < 0 else 0.002
    C, noise, unrelaxed = elastic_tensor(cryst, calc, fmax=fmax)
    C, noise = C / units.GPa, noise / units.GPa
    lowest = np.linalg.eigvalsh(C)[0]

    np.savetxt("ELASTIC_Cij.dat", C, fmt="%12.4f",
               header="Elastic constants in GPa, axes x y z of the POSCAR, order xx yy zz yz xz xy")
    with open("ELASTIC_Cij_GPa.dat", "w") as f:
        f.write("Elastic constants (GPa), axes x y z of the POSCAR\n")
        f.write("======================\n")
        for i in range(6):
            for j in range(i, 6):
                f.write(f" C_{i + 1}{j + 1} = {C[i, j] + 0.0:14.8f} GPa\n")
    with open("ELASTIC_fit_info.txt", "w") as f:
        f.write("Elastic constants from stresses at strains of +-0.5 %\n")
        f.write(f"stress of the starting cell (GPa)       = {pressure:.4f}\n")
        f.write(f"largest change by symmetry (GPa)        = {noise:.4f}\n")
        f.write(f"strained cells that did not relax       = {unrelaxed} of 12\n")
        f.write(f"lowest eigenvalue of the matrix (GPa)   = {lowest:.4f}"
                f"   ({'stable' if lowest > 0 else 'UNSTABLE'})\n")

    print("Cij (GPa), order xx yy zz yz xz xy:")
    print(np.array2string(C + 0.0, precision=2, suppress_small=True))
    print(f"Largest change by symmetry: {noise:.3f} GPa")
    if unrelaxed:
        print(f"Warning: in {unrelaxed} of 12 strained cells the atoms did not relax to {fmax} eV/Å.")
    if lowest <= 0:
        print("Warning: the crystal is not stable against strain (negative eigenvalue).")
    print("Wrote:\n  - ELASTIC_Cij_GPa.dat\n  - ELASTIC_Cij.dat\n  - ELASTIC_fit_info.txt\n")


# ==========================================
# 4. ASE Phonon Driver
# ==========================================

def run_ase_phonons(atoms, incar):
    """
    Run finite-displacement phonons using ASE.

    Trigger:
        IBRION = 5 or 6

    Interpretation:
        The provided POSCAR is the unit cell. Its atoms are displaced inside a
        3x3x3 supercell that ASE builds.
    """
    N = 3

    if atoms.cell.rank < 3:
        print("Error: ASE phonons require a proper 3D periodic cell.")
        sys.exit(1)

    nfree = incar.get("NFREE", 2)
    if nfree != 2:
        print("Warning: ASE Phonons is a central-difference finite-displacement workflow.")
        print(f"         Requested NFREE={nfree}; continuing with the ASE standard ±delta approach.")

    if incar["LEPSILON"] or incar["LCALCEPS"]:
        print("Warning: LEPSILON/LCALCEPS requested, but Born-charge / non-analytic")
        print("         correction is not used in this ASE wrapper.")

    if incar["IBRION"] == 6:
        print("Note: IBRION=6 requested.")
        print("      In the ASE backend, IBRION=5 and IBRION=6 are treated the same.")

    nsw = incar.get("NSW", 1)
    if nsw != 1:
        print(f"Warning: For VASP-style phonons, NSW is typically 1. You set NSW={nsw}.")
        print("         Continuing anyway.")

    # VASP default-like phonon displacement if POTIM missing or unreasonable
    potim = incar.get("POTIM", None)
    if potim is None or potim <= 0 or potim > 0.2:
        delta = 0.015
    else:
        delta = float(potim)
    
    print("\n--- ASE phonon mode (triggered by IBRION=5/6) ---")
    print(f"Using displacement delta = {delta:.6f} Å")
    print(f"Using ASE Phonons with supercell = {(N, N, N)}")
    print("The supplied POSCAR is the unit cell; it is repeated to this supercell.\n")

    # Run displaced calculations and build force constants
    ph = ase_phonons(atoms, load_calculator(incar["GRACE_MODEL"]), (N, N, N), delta)

    # Check equilibrium forces in the phonon reference structure
    try:
        fmin, fmax, i_min, i_max = ph.check_eq_forces()
        max_abs = max(abs(float(fmin)), abs(float(fmax)))
        print(f"Reference-cell max |force| before phonon postprocessing: {max_abs:.6e} eV/Å")
    except Exception:
        pass

    # Save force constants
    try:
        np.save("force_constants.npy", ph.get_force_constant())
        print("Wrote force_constants.npy")
    except Exception:
        pass

    # Reference energy on the unchanged structure
    atoms.calc = load_calculator(incar["GRACE_MODEL"])
    energy = atoms.get_potential_energy()

    # Gamma frequencies
    gamma_energies = np.ravel(ph.band_structure(np.zeros((1, 3)), verbose=False))

    with open("OSZICAR", "w") as f:
        f.write(f"   1 F= {energy:15.8E} E0= {energy:15.8E}  d E ={0.0:15.8E}\n")

    write_simple_phonon_outcar(atoms, energy, gamma_energies)

    ev_to_thz = 241.79893
    ev_to_cm1 = 8065.54429
    with open("phonon_gamma.dat", "w") as f:
        f.write("# mode   energy_eV   freq_THz   freq_cm-1\n")
        for i, e in enumerate(gamma_energies, start=1):
            f.write(f"{i:4d} {e:14.8f} {e*ev_to_thz:14.6f} {e*ev_to_cm1:14.6f}\n")

    print("Wrote:")
    print("  - OUTCAR")
    print("  - OSZICAR")
    print("  - CONTCAR")
    print("  - phonon_gamma.dat")

    # Optional phonon band structure
    if incar.get("LPHON_DISPERSION", False):
        print("\nLPHON_DISPERSION = .TRUE. -> computing phonon band structure...")
        try:
            # Use ASE's automatic high-symmetry path for the provided cell
            path = atoms.cell.bandpath(npoints=200)
            bs = ph.get_band_structure(path)
            make_band_plot(bs, filename="phonon_band.png")
            print("Wrote:")
            print("  - phonon_band.png")
        except Exception as e:
            print(f"Warning: phonon band structure failed: {e}")

    # Optional DOS
    if int(incar.get("PHON_DOS", 0)) > 0:
        print("\nPHON_DOS > 0 -> computing phonon DOS...")

        mesh = (
            parse_mesh_file("QPOINTS")
            or parse_mesh_file("KPOINTS")
            or (20, 20, 20)
        )
        nedos = int(incar.get("PHON_NEDOS", 1000))
        sigma = float(incar.get("PHON_SIGMA", 0.001))

        print(f"Using q-mesh = {mesh}, PHON_NEDOS = {nedos}, PHON_SIGMA = {sigma}")

        try:
            dos = ph.get_dos(kpts=mesh).sample_grid(npts=nedos, width=sigma)
            write_total_dos_file(dos, filename="phonon_dos.dat")
            make_dos_plot(dos, filename="phonon_dos.png")
            print("Wrote:")
            print("  - phonon_dos.dat")
            print("  - phonon_dos.png")
        except Exception as e:
            print(f"Warning: phonon DOS failed: {e}")

    print("\nASE phonon calculation completed successfully.\n")


# ==========================================
# 5. Main Execution Routine
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Mock VASP execution using GRACE Machine Learning Potential."
    )
    parser.add_argument("--poscar", default="POSCAR", help="Path to POSCAR file.")
    parser.add_argument("--incar", default="INCAR", help="Path to INCAR file.")
    args = parser.parse_args()

    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found!")
        sys.exit(1)

    if not os.path.exists(args.incar):
        print(f"Error: {args.incar} not found!")
        sys.exit(1)

    print("--- vasp-grace initialized ---")

    atoms = read(args.poscar, format="vasp")
    incar = parse_incar(args.incar)
    generate_dummy_potcar(atoms)

    ibrion = incar["IBRION"]
    nsw = incar["NSW"]
    isif = incar["ISIF"]
    ediffg = incar["EDIFFG"]
    fmax = abs(ediffg) if ediffg < 0 else 0.05

    # ==========================================
    # ROUTINE 0: Phonons (VASP-style trigger)
    # ==========================================
    if ibrion in (5, 6):
        run_ase_phonons(atoms, incar)

        # VASP-like behavior: for finite differences, also compute elastic tensor
        # when ISIF >= 3.
        if incar["ISIF"] >= 3:
            run_elastic_tensor(atoms, incar)

        return

    if ibrion in (7, 8):
        print("Error: IBRION=7/8 correspond to DFPT phonons in VASP.")
        print("This wrapper currently implements only ASE finite-displacement phonons")
        print("for IBRION=5/6.")
        sys.exit(1)

    # Non-phonon workflows use attached calculator directly
    atoms.calc = load_calculator(incar["GRACE_MODEL"])

    # ==========================================
    # ROUTINE A: Single Point
    # ==========================================
    if nsw <= 0 or ibrion == -1:
        print("Performing Single-Point Evaluation...")
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        stress = safe_get_stress(atoms)
        write_vasp_single_point(atoms, energy, forces, stress)
        print("Done. Wrote OUTCAR, OSZICAR, CONTCAR.")

    # ==========================================
    # ROUTINE B: Molecular Dynamics
    # ==========================================
    elif ibrion == 0:
        print(
            f"Performing Molecular Dynamics "
            f"(IBRION=0, TEBEG={incar['TEBEG']} K, POTIM={incar['POTIM']} fs)..."
        )

        if incar["TEBEG"] > 0:
            MaxwellBoltzmannDistribution(atoms, temperature_K=incar["TEBEG"])
            Stationary(atoms)
            ZeroRotation(atoms)

        dt = float(incar["POTIM"]) * units.fs if incar["POTIM"] is not None else 1.0 * units.fs
        temperature = incar["TEBEG"]

        if incar["ISIF"] >= 3:
            print("Using NPT Ensemble (ISIF>=3)...")
            target_pressure = 1.0 * units.bar
            md = MTKNPT(
                atoms,
                timestep=dt,
                temperature_K=temperature,
                pressure_au=target_pressure,
                tdamp=100 * dt,
                pdamp=1000 * dt,
                tchain=3,
                pchain=3,
                tloop=5,
                ploop=5,
            )
        else:
            if incar["MDALGO"] == 0:
                print("Using NVE Ensemble (Velocity Verlet, MDALGO=0)...")
                md = VelocityVerlet(atoms, timestep=dt)
            elif incar["MDALGO"] == 1:
                print("Using NVT Ensemble (Andersen Thermostat, MDALGO=1)...")
                md = Andersen(atoms, timestep=dt, temperature_K=temperature, andersen_prob=1e-4)
            elif incar["MDALGO"] == 2:
                print("Using NVT Ensemble (Berendsen Thermostat, MDALGO=2)...")
                md = NVTBerendsen(atoms, timestep=dt, temperature_K=temperature, taut=100 * units.fs)
            elif incar["MDALGO"] == 3:
                print("Using NVT Ensemble (Langevin Thermostat, MDALGO=3)...")
                md = Langevin(atoms, timestep=dt, temperature_K=temperature, friction=0.002)
            else:
                print("Fallback: Using NVE Ensemble (Velocity Verlet)...")
                md = VelocityVerlet(atoms, timestep=dt)

        observer = VaspWriterObserver(atoms, is_md=True)
        md.attach(observer, interval=1)
        md.run(nsw)         # ASE calls the observer for the starting point too
        reached = np.mean(observer.temperatures[len(observer.temperatures) // 2:])
        print(f"MD successfully completed. Mean temperature of the second half: {reached:.0f} K (TEBEG = {temperature:g} K).")
        if abs(reached - temperature) > max(0.1 * temperature, 10):
            constant_energy = incar["ISIF"] < 3 and incar["MDALGO"] not in (1, 2, 3)
            print("Warning: this is not the temperature you asked for. " +
                  ("At constant energy (MDALGO = 0) about half of the starting heat goes into the bonds: use MDALGO = 3."
                   if constant_energy else "Run longer, and leave out the first part of the run."))

    # ==========================================
    # ROUTINE C: Geometry Optimization
    # ==========================================
    else:
        print(f"Performing Geometry Optimization (IBRION={ibrion}, NSW={nsw}, ISIF={isif})...")

        if isif > 4:
            print(f"Warning: ISIF = {isif} is not available. Only the positions relax, the cell stays fixed.")
        if ediffg >= 0:
            print("Note: EDIFFG >= 0 is a limit for the energy in VASP. Here forces are relaxed below 0.05 eV/Å.")
        if isif == 3:
            opt_target = FrechetCellFilter(atoms)
        elif isif == 4:
            opt_target = FrechetCellFilter(atoms, constant_volume=True)
        else:
            opt_target = atoms

        if ibrion == 1:
            optimizer = LBFGS(opt_target, trajectory="grace_opt.traj", logfile="grace_opt.log")
        else:
            optimizer = FIRE2(opt_target, trajectory="grace_opt.traj", logfile="grace_opt.log")

        observer = VaspWriterObserver(atoms, is_md=False)
        optimizer.attach(observer, interval=1)
        converged = optimizer.run(fmax=fmax, steps=nsw)     # ASE calls the observer for the starting point too
        if converged:
            print("Optimization successfully completed.")
        else:
            print(f"Warning: NOT converged after NSW = {nsw} steps (limit {fmax} eV/Å). "
                  "Copy CONTCAR to POSCAR and continue.")


if __name__ == "__main__":
    main()