#!/usr/bin/env python3
"""
thermal_conductivity.py

Lattice thermal conductivity via Reverse Non-Equilibrium MD (rNEMD).

Implements the Müller-Plathe (1997) velocity-exchange method:

    1. Divide the cell into N slabs along the z-axis.
    2. Every `swap_interval` steps swap the z-velocity of the fastest atom in the
       cold slab (slab 0) with that of the slowest atom of the same element in
       the hot slab (slab N/2).
    3. This imposes a controlled heat flux J from cold→hot, and the system
       responds with a temperature gradient dT/dz (hot→cold).
    4. At steady state: κ = J / |dT/dz|

This method requires no per-atom stress tensor — it works with any force field
and is well-suited to GRACE MLIP.

Reference
---------
Müller-Plathe, F. J. Chem. Phys. 106, 6082 (1997).
https://doi.org/10.1063/1.473271

Usage
-----
    # Basic run at 300 K
    grace-kappa --poscar POSCAR --model GRACE-2L-OAM \\
                                   --temperature 300 --steps 200000

    # Custom slab count and swap interval
    grace-kappa --poscar POSCAR --model my_model.pb \\
                                   --temperature 500 --steps 300000 \\
                                   --nslabs 30 --swap_interval 50

Outputs
-------
    temperature_profile.dat   T(z) averaged over production phase
    kappa_convergence.dat     κ(t) running estimate during production
    kappa_summary.txt         final κ with error, slope, flux, fit quality, energy drift
    temperature_profile.png   plot of T(z) with linear fit
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
from ase import units
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

try:
    from .calculator import load_calculator
except ImportError:  # run as a plain script: python thermal_conductivity.py
    from calculator import load_calculator


# ──────────────────────────────────────────────────────────────────────────────
# Müller-Plathe rNEMD engine
# ──────────────────────────────────────────────────────────────────────────────

class MuellerPlatheNEMD:
    """
    Reverse NEMD thermal conductivity via velocity exchange.

    The cell is divided into slabs along the z-axis.
    Slab 0 (z ≈ 0)    → cold region (loses kinetic energy)
    Slab N/2 (z ≈ L/2) → hot region (gains kinetic energy)

    Heat current: J = ΔKE_total / (2 × t × A)
    (factor 2: heat flows in both ±z directions due to PBC)

    Thermal conductivity: κ = J / |dT/dz|   [W/mK]
    """

    def __init__(self, atoms, calc, n_slabs=20, swap_interval=20, temperature=300):
        self.atoms         = atoms
        self.calc          = calc
        self.n_slabs       = n_slabs
        self.swap_interval = swap_interval
        self.temperature   = temperature

        self.atoms.calc = calc

        if n_slabs < 6 or n_slabs % 2:
            raise ValueError(f"the number of slabs must be even and at least 6, not {n_slabs}")

        # Slabs are parallel to a and b, whatever the angles of the cell
        self.A  = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))   # Å²
        self.Lz = atoms.get_volume() / self.A                              # height of the cell, Å

        self.total_ke_transferred = 0.0   # eV
        self.n_swaps = 0
        self.step    = 0

        # Slab temperature accumulators (activated after equilibration)
        self.T_slab_sum  = np.zeros(n_slabs)
        self.T_slab_n    = np.zeros(n_slabs, dtype=int)
        self.T_samples   = []           # one row of slab temperatures per record
        self.kappa_log   = []           # (step, kappa_estimate)

    # ── slab assignment ─────────────────────────────────────────────────────

    def _get_slab_ids(self):
        z = self.atoms.get_scaled_positions(wrap=True)[:, 2]
        return (z * self.n_slabs).astype(int) % self.n_slabs

    # ── velocity exchange ────────────────────────────────────────────────────

    def _swap(self):
        """
        Exchange z-velocities between the fastest atom in slab 0 (cold)
        and the slowest atom of the same element in slab N//2 (hot).
        Returns kinetic energy transferred (eV) to the hot slab.
        """
        slab_ids = self._get_slab_ids()
        vz       = self.atoms.get_velocities()[:, 2]
        masses   = self.atoms.get_masses()
        elements = self.atoms.numbers
        cold, hot = slab_ids == 0, slab_ids == self.n_slabs // 2

        # Both atoms must have the same mass, or the exchange would change the total
        # energy and momentum. With several elements, take the one that carries most.
        best, i, j = 0.0, None, None
        for z in np.unique(elements):
            c, h = np.flatnonzero(cold & (elements == z)), np.flatnonzero(hot & (elements == z))
            if len(c) and len(h):
                a, b = c[np.argmax(vz[c] ** 2)], h[np.argmin(vz[h] ** 2)]
                gain = 0.5 * masses[a] * (vz[a] ** 2 - vz[b] ** 2)      # ASE units: this is eV
                if gain > best:
                    best, i, j = gain, a, b
        if i is None:
            return 0.0

        vel = self.atoms.get_velocities()
        vel[[i, j], 2] = vel[[j, i], 2]
        self.atoms.set_velocities(vel)
        self.total_ke_transferred += best
        self.n_swaps += 1
        return best

    # ── slab temperature ─────────────────────────────────────────────────────

    def _measure_slab_temperatures(self):
        """Compute instantaneous temperature in each slab."""
        slab_ids = self._get_slab_ids()
        vel      = self.atoms.get_velocities()
        masses   = self.atoms.get_masses()
        kB       = units.kB

        T_slab = np.zeros(self.n_slabs)
        for s in range(self.n_slabs):
            idx = np.where(slab_ids == s)[0]
            if len(idx) < 2:
                T_slab[s] = np.nan
                continue
            ke = 0.5 * np.sum(masses[idx, None] * vel[idx] ** 2)  # eV, in ASE units
            T_slab[s] = 2 * ke / (3 * len(idx) * kB)

        return T_slab

    # ── observer ─────────────────────────────────────────────────────────────

    def make_observer(self, equil_steps, record_interval=100, timestep_fs=1.0):
        """Return a callable observer to attach to the ASE MD object."""
        def observer():
            self.step += 1
            if self.step == equil_steps + 1:        # count the heat of the production phase only
                self.total_ke_transferred, self.n_swaps = 0.0, 0

            # Velocity swap
            if self.step % self.swap_interval == 0:
                self._swap()

            # Accumulate slab temperatures after equilibration
            if self.step > equil_steps and self.step % record_interval == 0:
                T_slab = self._measure_slab_temperatures()
                valid  = ~np.isnan(T_slab)
                self.T_slab_sum[valid] += T_slab[valid]
                self.T_slab_n[valid]   += 1
                self.T_samples.append(T_slab)

                # Running κ estimate
                if self.total_ke_transferred > 0 and self.T_slab_n.min() > 2:
                    kappa = self._estimate_kappa((self.step - equil_steps) * timestep_fs * 1e-3)
                    if kappa is not None:
                        self.kappa_log.append((self.step, kappa))

        return observer

    # ── thermal conductivity ─────────────────────────────────────────────────

    def _gradient(self, T_mean):
        """
        Slopes dT/dz (K/Å) between the cold and the hot slab, on both sides of the hot
        one, and R² of the two lines. The slabs where velocities are exchanged, and with
        12 or more slabs also their neighbours, are not part of the lines.
        """
        half, skip = self.n_slabs // 2, 2 if self.n_slabs >= 12 else 1
        z = (np.arange(self.n_slabs) + 0.5) / self.n_slabs * self.Lz
        slopes, quality = [], []
        for side in (np.arange(skip, half - skip + 1), np.arange(half + skip, self.n_slabs - skip + 1)):
            side = side[~np.isnan(T_mean[side])]
            if len(side) < 2:
                return None, None
            line = np.polyfit(z[side], T_mean[side], 1)
            rest = np.sum((T_mean[side] - np.polyval(line, z[side])) ** 2)
            spread = np.sum((T_mean[side] - T_mean[side].mean()) ** 2)
            slopes.append(line[0])
            quality.append(1 - rest / spread if spread > 0 else 0.0)
        return slopes, quality

    def _gradient_error(self, n_blocks=5):
        """Standard error of the mean slope, from blocks of the production phase."""
        blocks = np.array_split(np.array(self.T_samples), n_blocks) if len(self.T_samples) >= 2 * n_blocks else []
        slopes = [self._gradient(np.nanmean(b, axis=0))[0] for b in blocks]
        if not slopes or any(s is None for s in slopes):
            return np.inf
        return np.std([(lo - hi) / 2 for lo, hi in slopes], ddof=1) / np.sqrt(n_blocks)

    def _heat_flux(self, elapsed_ps):
        """W/m². Factor 2: heat flows to both sides of the hot slab."""
        return self.total_ke_transferred * units._e / (2 * elapsed_ps * 1e-12 * self.A * 1e-20)

    def _estimate_kappa(self, elapsed_ps):
        """
        Estimate κ from current accumulated T_slab and total transferred energy.
        Returns κ in W/mK, or None if insufficient data.
        """
        T_mean = np.where(self.T_slab_n > 0, self.T_slab_sum / np.maximum(self.T_slab_n, 1), np.nan)
        slopes, _ = self._gradient(T_mean)
        if slopes is None:
            return None
        dT_dz = (slopes[0] - slopes[1]) / 2         # K/Å; heat flows from hot to cold, so this is positive
        if dT_dz <= 0:
            return None
        return self._heat_flux(elapsed_ps) / (dT_dz * 1e10)      # W/mK

    def finalize(self, total_steps, timestep_fs, drift=None):
        """
        Compute final κ, write outputs. total_steps: steps of the production phase;
        drift: change of the total energy during this phase, eV per atom.
        """
        elapsed_ps = total_steps * timestep_fs * 1e-3

        mask   = self.T_slab_n > 0
        T_mean = np.where(mask, self.T_slab_sum / np.maximum(self.T_slab_n, 1), np.nan)
        z_centers = (np.arange(self.n_slabs) + 0.5) / self.n_slabs * self.Lz

        # Write temperature profile
        with open("temperature_profile.dat", "w") as f:
            f.write(f"# Müller-Plathe rNEMD temperature profile\n")
            f.write(f"# T_target={self.temperature} K, n_slabs={self.n_slabs}\n")
            f.write(f"{'#slab':>6}  {'z(A)':>10}  {'T(K)':>10}  {'n_samples':>10}\n")
            for s, (z, T, n) in enumerate(zip(z_centers, T_mean, self.T_slab_n)):
                f.write(f"{s:6d}  {z:10.4f}  {T:10.4f}  {n:10d}\n")
        print("Wrote temperature_profile.dat")

        # Write convergence log
        if self.kappa_log:
            with open("kappa_convergence.dat", "w") as f:
                f.write(f"{'#step':>10}  {'kappa(W/mK)':>14}\n")
                for step, k in self.kappa_log:
                    f.write(f"{step:10d}  {k:14.6f}\n")
            print("Wrote kappa_convergence.dat")

        # Final κ, only if the temperature difference is more than noise
        slopes, quality = self._gradient(T_mean)
        slope = (slopes[0] - slopes[1]) / 2 if slopes else np.nan
        error = self._gradient_error()
        kappa = self._estimate_kappa(elapsed_ps) if slope > 2 * error else None

        # Plot temperature profile
        valid = ~np.isnan(T_mean)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(z_centers[valid], T_mean[valid], "o-", ms=5)
        ax.axvline(self.Lz / 2, ls="--", c="r", alpha=0.5, label="hot slab")
        ax.axvline(0,           ls="--", c="b", alpha=0.5, label="cold slab")
        ax.set_xlabel("z (Å)")
        ax.set_ylabel("Temperature (K)")
        ax.set_title(f"rNEMD temperature profile  (T_target={self.temperature} K)")
        ax.legend()
        fig.tight_layout()
        fig.savefig("temperature_profile.png", dpi=300)
        plt.close(fig)
        print("Wrote temperature_profile.png")

        # Summary
        with open("kappa_summary.txt", "w") as f:
            f.write("Müller-Plathe rNEMD — thermal conductivity summary\n")
            f.write("=" * 50 + "\n")
            f.write(f"Target temperature    : {self.temperature} K\n")
            f.write(f"Mean temperature      : {np.nanmean(T_mean):.1f} K\n")
            f.write(f"Production steps      : {total_steps}\n")
            f.write(f"Timestep              : {timestep_fs} fs\n")
            f.write(f"Production time       : {elapsed_ps:.3f} ps\n")
            f.write(f"Swaps performed       : {self.n_swaps}\n")
            f.write(f"Total ΔKE transferred : {self.total_ke_transferred:.6f} eV\n")
            f.write(f"Heat flux             : {self._heat_flux(elapsed_ps):.4e} W/m²\n")
            if slopes:
                f.write(f"Slope, lower half     : {slopes[0]:.5f} K/Å   (R² = {quality[0]:.3f})\n")
                f.write(f"Slope, upper half     : {slopes[1]:.5f} K/Å   (R² = {quality[1]:.3f})\n")
                f.write(f"Mean slope            : {slope:.5f} ± {error:.5f} K/Å\n")
            if drift is not None:
                f.write(f"Energy drift          : {drift * 1000:.3f} meV/atom\n")
            if kappa:
                f.write(f"κ (W/mK)              : {kappa:.4f} ± {kappa * error / slope:.4f}\n")
                f.write(f"This is the value for a cell of {self.Lz:.0f} Å. In a crystal it grows with the length:\n"
                        "repeat it for longer cells and extrapolate 1/κ against 1/L. The error is the noise only.\n")
            else:
                f.write("κ                     : no result, the slope is not larger than twice its error\n")
        print("Wrote kappa_summary.txt")
        if kappa:
            print(f"\nThermal conductivity κ = {kappa:.4f} ± {kappa * error / slope:.4f} W/mK")
            print(f"This is the value for a cell of {self.Lz:.0f} Å: repeat it for longer cells and extrapolate.")
        else:
            print("\nNo conductivity: the temperature slope is not larger than twice its error.")
            print("Run longer, or exchange velocities more often (--swap_interval).")
        return kappa


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Lattice thermal conductivity via Müller-Plathe reverse NEMD with GRACE."
    )
    parser.add_argument("--poscar",       default="POSCAR",       help="Input structure.")
    parser.add_argument("--model",        default="GRACE-2L-OAM", help="GRACE model.")
    parser.add_argument("--temperature",  type=float, default=300, help="Target T in K.")
    parser.add_argument("--steps",        type=int, default=200000,help="Total MD steps.")
    parser.add_argument("--equil_frac",   type=float, default=0.4, help="Fraction of steps for equilibration (default 0.4).")
    parser.add_argument("--timestep",     type=float, default=1.0, help="MD timestep in fs (default 1.0).")
    parser.add_argument("--nslabs",       type=int, default=20,    help="Number of slabs, even (default 20).")
    parser.add_argument("--swap_interval",type=int, default=20,    help="Steps between swaps (default 20).")
    args = parser.parse_args()
    if args.nslabs < 6 or args.nslabs % 2:
        parser.error("--nslabs must be even and at least 6")

    if not os.path.exists(args.poscar):
        print(f"Error: {args.poscar} not found."); sys.exit(1)

    atoms = read(args.poscar, format="vasp")
    print(f"Loaded: {len(atoms)} atoms from {args.poscar}")

    # Load GRACE model
    calc = load_calculator(args.model)

    # Initialise velocities
    # Half of the kinetic energy goes into the vibrations' potential energy: start with twice as much
    MaxwellBoltzmannDistribution(atoms, temperature_K=2 * args.temperature)
    Stationary(atoms)
    ZeroRotation(atoms)

    equil_steps = int(args.steps * args.equil_frac)
    prod_steps  = args.steps - equil_steps

    print(f"\n--- Müller-Plathe rNEMD ---")
    print(f"Temperature   : {args.temperature} K")
    print(f"Total steps   : {args.steps}  (equil={equil_steps}, prod={prod_steps})")
    print(f"Timestep      : {args.timestep} fs")
    print(f"Slabs         : {args.nslabs}")
    print(f"Swap interval : {args.swap_interval} steps\n")

    nemd = MuellerPlatheNEMD(
        atoms, calc,
        n_slabs=args.nslabs,
        swap_interval=args.swap_interval,
        temperature=args.temperature,
    )

    dt = args.timestep * units.fs
    md = VelocityVerlet(atoms, timestep=dt)
    observer = nemd.make_observer(equil_steps, record_interval=50, timestep_fs=args.timestep)
    md.attach(observer, interval=1)

    print("Running MD...")
    md.run(equil_steps)
    start = atoms.get_total_energy()
    md.run(prod_steps)

    nemd.finalize(prod_steps, args.timestep, drift=(atoms.get_total_energy() - start) / len(atoms))
    write("CONTCAR_kappa", atoms, format="vasp")
    print("Final structure written to CONTCAR_kappa")


if __name__ == "__main__":
    main()
