#!/usr/bin/env python3
"""
diffusion.py

Diffusion coefficients, ionic conductivity and activation energy from MD
trajectories, with error bars.

Method
------
    1. Unwrap the trajectory and remove the drift of the host framework.
    2. Mean squared displacement (MSD), averaged over all time origins (FFT).
    3. Tracer diffusion  D* = slope of MSD(t) / 6, fitted between --fit_window
       fractions of one block, which skips the vibrations at short times and the
       poorly averaged long times.
    4. Charge diffusion  Dσ from the MSD of the summed displacement of all mobile
       ions. It contains the correlations between ions that D* misses.
    5. Conductivity  σ = n (z e)² Dσ / (kB T), and the Nernst-Einstein value from
       D*. Haven ratio  H = D* / Dσ.
    6. Error bars: standard error over --blocks independent pieces of the run.
    7. With three or more temperatures, a weighted Arrhenius fit gives the
       activation energy and the values extrapolated to --extrapolate.

Usage
-----
    # One temperature, frames saved every 2 fs
    grace-diffusion --traj XDATCAR --temperature 800 --species Li --timestep 2.0

    # Activation energy and room-temperature conductivity
    grace-diffusion --traj 600K/XDATCAR 800K/XDATCAR 1000K/XDATCAR \\
        --temperature 600 800 1000 --species Li --timestep 2.0 --extrapolate 300

Outputs
-------
    diffusion.dat         T, D*, Dσ, conductivities, Haven ratio, errors
    msd_<i>_<T>K.dat      lag time, MSD (total, x, y, z), charge MSD
    diffusion.png         MSD curves, and the Arrhenius plot when there is one
    diffusion_summary.txt everything in words, including warnings

The cell must be fixed (NVT or NVE): an XDATCAR written by vasp-grace holds only
the first cell of an NPT run.
"""

import os
import sys
import argparse
import numpy as np
from ase import units
from ase.io import read

KB_J = units._k
E_C = units._e
KB_EV = units.kB
A2PS_TO_CM2S = 1e-4


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory
# ──────────────────────────────────────────────────────────────────────────────

def unwrap(scaled):
    """Continuous fractional coordinates from (frames, atoms, 3) wrapped ones, and
    the largest step between frames in cell units (above about 0.4 is unsafe)."""
    step = np.diff(scaled, axis=0)
    step -= np.round(step)
    largest = float(np.abs(step).max()) if len(step) else 0.0
    out = np.empty_like(scaled)
    out[0] = scaled[0]
    out[1:] = scaled[0] + np.cumsum(step, axis=0)
    return out, largest


def mobile_displacements(frames, species):
    """
    Cartesian positions (Å) of the mobile ions, unwrapped, relative to the centre of
    mass of the other atoms (of all atoms if every atom is mobile).

    Returns (positions (frames, ions, 3), volume, list of warnings).
    """
    symbols = np.array(frames[0].get_chemical_symbols())
    mobile = symbols == species
    if not mobile.any():
        raise ValueError(f"no {species} atoms in the trajectory (it has {sorted(set(symbols))})")
    warnings = []
    cells = np.array([a.cell.array for a in frames])
    if np.abs(cells - cells[0]).max() > 1e-6:
        warnings.append("the cell changes during the run; the average cell is used")
    cell = cells.mean(axis=0)
    frac, largest = unwrap(np.array([a.get_scaled_positions(wrap=False) for a in frames]))
    if largest > 0.4:
        warnings.append(f"an atom moves {largest:.2f} cell lengths between saved frames; save frames "
                        "more often, the unwrapping is not reliable")
    r = frac @ cell
    host = ~mobile if (~mobile).any() else mobile
    masses = frames[0].get_masses()[host]
    drift = np.einsum("a,tax->tx", masses, r[:, host]) / masses.sum()
    return r[:, mobile] - drift[:, None, :], float(abs(np.linalg.det(cell))), warnings


# ──────────────────────────────────────────────────────────────────────────────
# Mean squared displacement and its slope
# ──────────────────────────────────────────────────────────────────────────────

def msd_fft(r):
    """MSD (frames, 3) per Cartesian axis of r (frames, particles, 3), averaged over
    particles and over all time origins, in O(T log T)."""
    r = r - r.mean(axis=0)
    n = len(r)
    counts = np.arange(n, 0, -1)[:, None]
    corr = np.zeros((n, 3))
    for start in range(0, r.shape[1], 64):          # in chunks, to limit memory
        f = np.fft.rfft(r[:, start:start + 64], n=2 * n, axis=0)
        corr += np.fft.irfft(np.abs(f)**2, n=2 * n, axis=0)[:n].sum(axis=1)
    c = np.concatenate([np.zeros((1, 3)), np.cumsum((r**2).sum(axis=1), axis=0)])
    lags = np.arange(n)
    squares = (c[n] - c[lags]) + c[n - lags]
    return (squares - 2 * corr) / counts / r.shape[1]


def _slope(msd, dt, lo, hi):
    t = np.arange(lo, hi) * dt
    return np.polyfit(t, msd[lo:hi], 1)[0]


def analyse(r, volume, dt_ps, temperature, charge=1.0, blocks=4, window=(0.1, 0.5)):
    """
    D*, Dσ (Å²/ps), conductivities (S/cm) and Haven ratio with block errors, for ion
    positions r (frames, ions, 3) saved every dt_ps.
    """
    n_frames, n_ions, _ = r.shape
    length = n_frames // blocks
    lo, hi = max(1, int(window[0] * length)), int(window[1] * length) + 1
    if hi - lo < 5:
        raise ValueError(f"{n_frames} frames are too few for {blocks} blocks; run longer or lower --blocks")

    def coefficients(x):
        tracer = msd_fft(x)
        collective = msd_fft(x.sum(axis=1, keepdims=True)) / n_ions
        axes = _slope(tracer, dt_ps, lo, hi) / 2
        return tracer, collective, axes, axes.mean(), _slope(collective, dt_ps, lo, hi).mean() / 2

    tracer, collective, axes, d_tracer, d_charge = coefficients(r)
    pieces = [coefficients(r[i * length:(i + 1) * length])[2:] for i in range(blocks)]

    def error(values):
        return np.std(values, axis=0, ddof=1) / np.sqrt(blocks) if blocks > 1 else np.nan

    total = tracer.sum(axis=1)
    t = np.arange(lo, hi) * dt_ps
    # exponent of MSD ~ t^β in the window, after taking off the vibrational offset
    offset = max(0.0, np.polyfit(t, total[lo:hi], 1)[1])
    y = total[lo:hi] - offset
    beta = np.polyfit(np.log(t), np.log(y), 1)[0] if (y > 0).all() else np.nan
    # Å²/ps -> S/cm
    to_sigma = (n_ions / (volume * 1e-24) * (charge * E_C)**2 / (KB_J * temperature)) * A2PS_TO_CM2S
    err_t, err_c = error([p[1] for p in pieces]), error([p[2] for p in pieces])
    return {
        "temperature": temperature, "n_ions": n_ions, "time_ps": (n_frames - 1) * dt_ps,
        "window_ps": (lo * dt_ps, (hi - 1) * dt_ps), "beta": float(beta),
        "msd_window_end": float(total[hi - 1]),
        "D": float(d_tracer), "D_err": float(err_t),
        "D_axes": axes, "D_axes_err": error([p[0] for p in pieces]),
        "D_charge": float(d_charge), "D_charge_err": float(err_c),
        "sigma_NE": float(d_tracer * to_sigma), "sigma_NE_err": float(err_t * to_sigma),
        "sigma": float(d_charge * to_sigma), "sigma_err": float(err_c * to_sigma),
        "haven": float(d_tracer / d_charge) if d_charge > 0 else np.nan,
        "lag_ps": np.arange(n_frames) * dt_ps, "msd": tracer, "msd_charge": collective.sum(axis=1),
    }


def quality(res):
    """Warnings about one result, in words."""
    out = []
    if not res["D"] > 2 * res["D_err"]:
        out.append("D* is not resolved (below twice its error): run longer or hotter")
    if res["msd_window_end"] < 4.0:
        out.append(f"ions move only {np.sqrt(max(res['msd_window_end'], 0)):.1f} Å (rms) in the fit window, less "
                   "than a typical hop: this may be vibration, not diffusion")
    if np.isfinite(res["beta"]) and not 0.8 < res["beta"] < 1.2:
        out.append(f"MSD grows as t^{res['beta']:.2f}, not linearly: not in the diffusive regime")
    if not res["D_charge"] > 2 * res["D_charge_err"]:
        out.append("Dσ is not resolved; use the Nernst-Einstein conductivity and do not quote a Haven ratio")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Arrhenius
# ──────────────────────────────────────────────────────────────────────────────

def arrhenius(temps, d, d_err):
    """
    Weighted fit of ln D = ln D0 - Ea / (kB T). Returns a dict with Ea (eV), its
    error, ln D0, the covariance and predict(T) -> (D, relative error).
    """
    temps, d, d_err = (np.asarray(x, dtype=float) for x in (temps, d, d_err))
    x, y, s = -1 / (KB_EV * temps), np.log(d), d_err / d
    if not np.all(np.isfinite(s) & (s > 0)):
        s = np.ones_like(y)
    A = np.stack([x, np.ones_like(x)], axis=1) / s[:, None]
    cov = np.linalg.inv(A.T @ A)
    p = cov @ A.T @ (y / s)
    dof = len(y) - 2
    chi2 = float((((y - p[0] * x - p[1]) / s)**2).sum())
    if dof > 0:
        cov = cov * max(1.0, chi2 / dof)      # scatter larger than the error bars counts

    def predict(T):
        j = np.array([-1 / (KB_EV * T), 1.0])
        return float(np.exp(j @ p)), float(np.sqrt(j @ cov @ j))

    return {"Ea": float(p[0]), "Ea_err": float(np.sqrt(cov[0, 0])), "lnD0": float(p[1]),
            "chi2_dof": chi2 / dof if dof else np.nan, "predict": predict}


# ──────────────────────────────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────────────────────────────

def write_outputs(results, fit, species, charge, extrapolate, density):
    for i, r in enumerate(results):
        n = int(np.searchsorted(r["lag_ps"], r["window_ps"][1] * 1.5))
        np.savetxt(f"msd_{i}_{r['temperature']:g}K.dat",
                   np.column_stack([r["lag_ps"], r["msd"].sum(axis=1), r["msd"], r["msd_charge"]])[:n],
                   fmt="%14.6f", header="lag_ps  MSD_A2  MSD_x  MSD_y  MSD_z  MSD_charge_per_ion")
    with open("diffusion.dat", "w", encoding="utf-8") as f:
        f.write("# T_K  D*_cm2/s  err  Dsigma_cm2/s  err  sigma_NE_S/cm  err  sigma_S/cm  err  Haven\n")
        for r in results:
            c = A2PS_TO_CM2S
            f.write(f"{r['temperature']:8.1f} {r['D']*c:11.3e} {r['D_err']*c:9.1e} {r['D_charge']*c:11.3e} "
                    f"{r['D_charge_err']*c:9.1e} {r['sigma_NE']:11.3e} {r['sigma_NE_err']:9.1e} "
                    f"{r['sigma']:11.3e} {r['sigma_err']:9.1e} {r['haven']:7.2f}\n")

    lines = [f"Diffusion of {species} (charge {charge:+g})", ""]
    for r in results:
        c = A2PS_TO_CM2S
        lines += [f"T = {r['temperature']:g} K, {r['n_ions']} ions, {r['time_ps']:.1f} ps, "
                  f"fit from {r['window_ps'][0]:.2f} to {r['window_ps'][1]:.2f} ps",
                  f"  D*  = {r['D']*c:.3e} ± {r['D_err']*c:.1e} cm²/s   "
                  f"(x, y, z: {', '.join(f'{v*c:.2e}' for v in r['D_axes'])})",
                  f"  Dσ  = {r['D_charge']*c:.3e} ± {r['D_charge_err']*c:.1e} cm²/s",
                  f"  σ   = {r['sigma']*1e3:.4g} ± {r['sigma_err']*1e3:.2g} mS/cm "
                  f"(Nernst-Einstein {r['sigma_NE']*1e3:.4g} ± {r['sigma_NE_err']*1e3:.2g})",
                  f"  Haven ratio = {r['haven']:.2f}"]
        lines += [f"  WARNING: {w}" for w in r["warnings"]] + [""]
    if fit:
        lines.append(f"Activation energy Ea = {fit['Ea']:.3f} ± {fit['Ea_err']:.3f} eV (from D*, chi²/dof = {fit['chi2_dof']:.2f})")
        for T in extrapolate:
            D, rel = fit["predict"](T)
            s = density * (charge * E_C)**2 * D * A2PS_TO_CM2S / (KB_J * T)
            lines.append(f"Extrapolated to {T:g} K: D* = {D*A2PS_TO_CM2S:.2e} cm²/s, Nernst-Einstein "
                         f"σ = {s*1e3:.3g} mS/cm, each within a factor {np.exp(rel):.1f} (1 sigma)")
        if any(T < min(r["temperature"] for r in results) for T in extrapolate):
            lines.append("The extrapolation assumes the same mechanism and phase down to that temperature.")
    text = "\n".join(lines)
    with open("diffusion_summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    plot(results, fit, species, extrapolate)


def plot(results, fit, species, extrapolate):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2 if fit else 1, figsize=(10 if fit else 5.5, 4.2), squeeze=False)
    ax = axes[0, 0]
    for r in results:
        lo, hi = r["window_ps"]
        n = int(np.searchsorted(r["lag_ps"], hi * 1.5))
        line, = ax.plot(r["lag_ps"][:n], r["msd"].sum(axis=1)[:n], label=f"{r['temperature']:g} K")
        ax.axvspan(lo, hi, color=line.get_color(), alpha=0.05)
    ax.set(xlabel="Lag time (ps)", ylabel=f"MSD of {species} (Å²)", title="Shaded: fit window")
    ax.legend()
    if fit:
        ax = axes[0, 1]
        T = np.array([r["temperature"] for r in results])
        D, err = (np.array([r[k] for r in results]) * A2PS_TO_CM2S for k in ("D", "D_err"))
        ax.errorbar(1000 / T, D, yerr=err, fmt="o", capsize=3)
        x = np.linspace(1000 / T.max(), 1000 / min([T.min(), *extrapolate]), 50)
        ax.plot(x, [fit["predict"](1000 / v)[0] * A2PS_TO_CM2S for v in x], "-")
        ax.set(yscale="log", xlabel="1000 / T (1/K)", ylabel="D* (cm²/s)",
               title=f"Ea = {fit['Ea']:.3f} ± {fit['Ea_err']:.3f} eV")
    fig.tight_layout()
    fig.savefig("diffusion.png", dpi=200)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Diffusion coefficient, ionic conductivity and activation "
                                            "energy from fixed-cell MD trajectories.")
    p.add_argument("--traj", nargs="+", default=["XDATCAR"], help="Trajectory files, one per temperature.")
    p.add_argument("--temperature", type=float, nargs="+", required=True, metavar="T",
                   help="Temperature in K of each trajectory, in the same order.")
    p.add_argument("--species", default="Li", help="Mobile species (default: Li).")
    p.add_argument("--charge", type=float, default=1.0, help="Charge of the mobile ion in e (default: 1).")
    p.add_argument("--timestep", type=float, required=True, help="Time between saved frames in fs.")
    p.add_argument("--stride", type=int, default=1, help="Read every Nth frame (time is scaled to match).")
    p.add_argument("--equil", type=float, default=0.0, help="Skip this many ps at the start (default: 0).")
    p.add_argument("--blocks", type=int, default=4, help="Independent blocks for the error bars (default: 4).")
    p.add_argument("--fit_window", type=float, nargs=2, default=(0.1, 0.5), metavar=("LO", "HI"),
                   help="Fit range as fractions of one block (default: 0.1 0.5).")
    p.add_argument("--extrapolate", type=float, nargs="*", default=[300.0], metavar="T",
                   help="Temperatures to extrapolate to (default: 300).")
    args = p.parse_args()
    if len(args.traj) != len(args.temperature):
        p.error("--traj and --temperature need the same number of entries")
    if args.blocks < 2:
        p.error("--blocks must be at least 2")
    if not 0 <= args.fit_window[0] < args.fit_window[1] <= 1:
        p.error("--fit_window needs 0 <= LO < HI <= 1")
    for f in args.traj:
        if not os.path.exists(f):
            print(f"Error: {f} not found."); sys.exit(1)

    dt_ps = args.timestep * args.stride * 1e-3
    results, density = [], []
    for f, T in zip(args.traj, args.temperature):
        frames = read(f, index=f"::{args.stride}")[int(round(args.equil / dt_ps)):]
        print(f"{f}: {len(frames)} frames, {T:g} K")
        try:
            r, volume, warnings = mobile_displacements(frames, args.species)
            res = analyse(r, volume, dt_ps, T, args.charge, args.blocks, args.fit_window)
        except (ValueError, IndexError) as err:
            print(f"Error: {f}: {err}"); sys.exit(1)
        res["warnings"] = warnings + quality(res)
        results.append(res)
        density.append(res["n_ions"] / (volume * 1e-24))

    good = [r for r in results if r["D"] > 2 * r["D_err"]]
    fit = None
    if len(results) > 1:
        if len({r["temperature"] for r in good}) >= 3:
            fit = arrhenius(*zip(*[(r["temperature"], r["D"], r["D_err"]) for r in good]))
        else:
            print("Fewer than three temperatures with a resolved D*: no Arrhenius fit.")
    write_outputs(results, fit, args.species, args.charge, args.extrapolate, float(np.mean(density)))
    print("\nWritten: diffusion.dat, diffusion_summary.txt, diffusion.png, msd_*.dat")


if __name__ == "__main__":
    main()
