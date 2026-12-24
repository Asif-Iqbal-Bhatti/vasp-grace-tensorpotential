#!/usr/bin/env python3
"""
finetune.py

Fine-tune a GRACE foundation model on your own VASP calculations, and measure what it
brought on runs the training never saw.

What it does
------------
    1. Collects frames from every vasprun.xml (or .xml.gz, .extxyz) below --data.
    2. Drops frames that would spoil the fit: electronic loop stopped at NELM, no
       electronic loop at all (machine-learned VASP steps), fixed charge density (band
       structures), or huge forces.
    3. Refuses runs whose energies cannot be compared: different ENCUT, functional, vdW
       correction, +U or POTCAR.
    4. Splits by run, never by frame. Neighbouring MD frames are almost equal, and a
       random split would report a flattering error. A run that continues another one
       stays with it. Three sets: training, validation (picks the best checkpoint) and
       test (used only for the final report).
    5. Writes the input for gracemaker, runs it, and compares both models on the test set.

Energies are VASP free energies (TOTEN), the ones that belong to the forces. The constant
per element between your POTCARs and the foundation model is fitted on the training set.

Usage
-----
    grace-finetune --data runs/                             # everything below runs/
    grace-finetune --data runs/ --dry_run                   # check the data, write inputs
    grace-finetune --data runs/ --model GRACE-2L-OAM --updates 5000
    grace-finetune --out finetune --evaluate                # report only, e.g. after
                                                            # training on a cluster

Outputs (in --out, default finetune/)
-------
    train.extxyz, val.extxyz, test.extxyz, input.yaml
    data_report.txt     every run: frames used and dropped, and the set it is in
    report.txt          energy, force and stress errors before and after
    seed/1/final_model  the model: use it as --model finetune/seed/1/final_model

Limits: the errors hold for structures like those in the test set. Run grace-check on
the new model, and grace-active-learning to find what is still missing.
"""

import gzip
import os
import shutil
import subprocess
import sys
import argparse
from xml.etree import ElementTree

import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import atomic_numbers
from ase.io import read, write

try:
    from .calculator import load_calculator, DEFAULT_MODEL
except ImportError:  # run as a plain script: python finetune.py
    from calculator import load_calculator, DEFAULT_MODEL

# settings that shift energies: runs that differ cannot be mixed
MUST_MATCH = ("ENMAX", "GGA", "METAGGA", "LHFCALC", "HFSCREEN", "AEXX", "IVDW", "LUSE_VDW", "LDAU", "LDAUU")
# settings that change them a little
SHOULD_MATCH = ("ISPIN", "LASPH", "PREC", "ISMEAR", "SIGMA")
SETS = ("train", "val", "test")


# ──────────────────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────────────────

class Run:
    """Frames of one calculation, with what was dropped and why."""

    def __init__(self, name):
        self.name, self.frames, self.settings, self.potcar = name, [], {}, {}
        self.dropped = {}

    def drop(self, why):
        self.dropped[why] = self.dropped.get(why, 0) + 1


def _rows(node):
    return np.array([v.text.split() for v in node.findall("v")], dtype=float)


def _setting(node):
    text = " ".join((node.text or "").split())
    try:
        return round(float(text), 6)
    except ValueError:
        return text


def read_vasprun(path):
    """
    A Run from vasprun.xml. A file cut off by a killed job gives the frames before the cut.
    """
    run = Run(path)
    symbols, nelm, icharg = None, None, 0
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
        try:
            for _, el in ElementTree.iterparse(f):
                if el.tag in ("parameters", "incar"):
                    first = {}       # some versions repeat a name later, for another module (NELM = 1)
                    for i in [*el.iter("i"), *el.iter("v")]:
                        first.setdefault(i.get("name"), _setting(i))
                    run.settings.update({k: first[k] for k in MUST_MATCH + SHOULD_MATCH if k in first})
                    nelm, icharg = first.get("NELM", nelm), first.get("ICHARG", icharg)
                elif el.tag == "atominfo":
                    symbols = [rc.find("c").text.strip() for rc in el.find("array[@name='atoms']/set")]
                    symbols = [{"X": "Xe", "r": "Zr"}.get(s, s) for s in symbols]        # VASP's own spelling
                    if not set(symbols) <= set(atomic_numbers):
                        raise ValueError(f"{path}: unknown element in {sorted(set(symbols))}")
                    for rc in el.find("array[@name='atomtypes']/set"):
                        c = [x.text.strip() for x in rc.findall("c")]
                        run.potcar[c[1]] = c[4]
                elif el.tag == "calculation":
                    if icharg >= 10:
                        run.drop("not self-consistent (ICHARG)")
                    else:
                        _add_frame(run, el, symbols, nelm)
                    el.clear()
        except ElementTree.ParseError:
            run.drop("incomplete file")
    return run


def _add_frame(run, el, symbols, nelm):
    forces, structure = el.find("varray[@name='forces']"), el.find("structure")
    energy = el.find("energy/i[@name='e_fr_energy']")
    steps = len(el.findall("scstep"))
    if forces is None or structure is None or energy is None:
        return run.drop("no forces or energy")
    if steps == 0:
        return run.drop("no electronic steps")
    if nelm and steps >= nelm:
        return run.drop("electronic loop not converged")
    try:
        e, f = float(energy.text), _rows(forces)
    except ValueError:                                  # VASP prints ****** on overflow
        return run.drop("unreadable numbers")
    atoms = Atoms(symbols, cell=_rows(structure.find("crystal/varray[@name='basis']")), pbc=True,
                  scaled_positions=_rows(structure.find("varray[@name='positions']")))
    stress = el.find("varray[@name='stress']")
    if stress is not None:
        s = -0.1 * units.GPa * _rows(stress)            # kB, VASP sign
        stress = s[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    atoms.calc = SinglePointCalculator(atoms, energy=e, free_energy=e, forces=f, stress=stress)
    run.frames.append(atoms)


def read_extxyz(path):
    run = Run(path)
    for a in read(path, index=":", format="extxyz"):
        if a.calc is None or not {"energy", "forces"} <= set(a.calc.results):
            run.drop("no forces or energy")
        else:
            res = a.calc.results
            res["energy"] = res["free_energy"] = res.get("free_energy", res["energy"])    # the one that fits the forces
            run.frames.append(a)
    return run


def collect(folders, fmax=30.0, per_run=50):
    """All runs below the folders. At most per_run frames of each, evenly spaced."""
    files = []
    for folder in folders:
        if os.path.isfile(folder):
            files.append(folder)
        for root, _, names in os.walk(folder):
            files += [os.path.join(root, n) for n in names
                      if n.endswith((".extxyz", "vasprun.xml", "vasprun.xml.gz"))]
    runs = []
    for path in sorted(set(files)):
        try:
            run = read_extxyz(path) if path.endswith(".extxyz") else read_vasprun(path)
        except Exception as err:  # one unreadable file must not stop the collection; it is reported
            run = Run(path)
            run.drop(f"unreadable file ({type(err).__name__}: {err})")
        good = []
        for a in run.frames:
            f = np.linalg.norm(a.get_forces(apply_constraint=False), axis=1).max()
            if np.isfinite(f) and f <= fmax:
                good.append(a)
            else:
                run.drop(f"force above {fmax:g} eV/Å")
        if len(good) > per_run:
            good = [good[i] for i in np.linspace(0, len(good) - 1, per_run).round().astype(int)]
        run.frames = good
        runs.append(run)
    return runs


def _effective(run, key):
    """The setting in a form that does not depend on the VASP version or on defaults."""
    s = run.settings

    def off(v):
        return v in (None, "", "--", "F", "None", 0.0)

    if key == "GGA" and off(s.get("GGA")):
        return "PE" if run.potcar and all("PBE" in v for v in run.potcar.values()) else "from POTCAR"
    if key in ("HFSCREEN", "AEXX") and off(s.get("LHFCALC")):
        return "off"
    if key == "LDAUU":       # U is listed per element in the order of the POSCAR
        return "off" if off(s.get("LDAU")) else sorted(zip(run.potcar, str(s.get(key, "")).split()))
    return "off" if off(s.get(key)) else s[key]


def differences(runs):
    """(fatal, minor): messages about runs whose settings differ from the most common ones."""
    runs = [r for r in runs if r.settings and r.frames]
    out = {MUST_MATCH: [], SHOULD_MATCH: []}

    def check(key, value, level):
        have = [(value(r), r.name) for r in runs if value(r) is not None]
        values = [v for v, _ in have]
        if len(set(map(str, values))) > 1:
            common = max(set(map(str, values)), key=list(map(str, values)).count)
            odd = [f"{name} ({v})" for v, name in have if str(v) != common]
            out[level].append(f"{key}: {common} in most runs, but not in " + ", ".join(odd[:4])
                              + (f" and {len(odd) - 4} more" if len(odd) > 4 else ""))

    for level in out:
        for key in level:
            check(key, lambda r, k=key: _effective(r, k), level)
    for el in sorted({e for r in runs for e in r.potcar}):
        check(f"POTCAR of {el}", lambda r, e=el: r.potcar.get(e), MUST_MATCH)
    return out[MUST_MATCH], out[SHOULD_MATCH]


# ──────────────────────────────────────────────────────────────────────────────
# Splitting
# ──────────────────────────────────────────────────────────────────────────────

def same_structure(a, b, tol=0.05):
    if len(a) != len(b) or (a.numbers != b.numbers).any() or not np.allclose(a.cell, b.cell, atol=tol):
        return False
    d = a.get_scaled_positions() - b.get_scaled_positions()
    return np.sqrt((((d - d.round()) @ a.cell.array)**2).sum(1).mean()) < tol


def linked(runs):
    """
    Groups of runs that belong together: one starts or ends where another ends (restarts,
    copies, relaxations into the same minimum). Runs that only start from the same
    structure, such as MD at several temperatures, are independent.
    """
    group = list(range(len(runs)))
    ends = [(r.frames[0], r.frames[-1]) for r in runs]
    for i in range(len(runs)):
        for j in range(i):
            if group[i] != group[j] and any(
                    same_structure(ends[i][a], ends[j][b]) for a, b in ((0, 1), (1, 0), (1, 1))):
                old = group[i]
                group = [group[j] if g == old else g for g in group]
    return [[k for k, g in enumerate(group) if g == name] for name in dict.fromkeys(group)]


def split(runs, seed=1, share=0.1):
    """
    Frames of each set, the set of each run, and a warning or None. With fewer than
    three independent runs, every run is cut in time, with a gap between the pieces.
    """
    groups = linked(runs)
    sets = {k: [] for k in SETS}
    if len(groups) < 3:
        for r in runs:
            n = len(r.frames)
            a, b, gap = int(0.75 * n), int(0.875 * n), max(1, n // 40)
            sets["train"] += r.frames[:a]
            sets["val"] += r.frames[a + gap:b]
            sets["test"] += r.frames[b + gap:]
        if not all(sets.values()):
            raise ValueError("too few frames: need three independent runs, or one run with about 30 frames")
        return sets, ["cut in time"] * len(runs), (
            "fewer than three independent runs: each run was cut in time instead. The test frames come from the same "
            "trajectory as the training frames, so the errors are optimistic")
    want = share * sum(len(r.frames) for r in runs)
    elements = [{s for k in g for s in runs[k].frames[0].symbols} for g in groups]
    rng = np.random.default_rng(seed)
    for _ in range(500):
        order = list(rng.permutation(len(groups)))
        members = {k: [] for k in SETS}
        for name in ("test", "val"):
            spare = 2 if name == "test" else 1
            while len(order) > spare and sum(len(runs[k].frames) for g in members[name] for k in groups[g]) < want:
                members[name].append(order.pop())
        members["train"] = order
        if set().union(*elements) == set().union(*(elements[g] for g in order)):
            break
    else:
        raise ValueError("some elements occur in too few runs to train on them and also test them; add runs with them")
    where = {k: name for name in SETS for g in members[name] for k in groups[g]}
    for k in sorted(where):
        sets[where[k]] += runs[k].frames
    return sets, [where[k] for k in range(len(runs))], None


# ──────────────────────────────────────────────────────────────────────────────
# Training and report
# ──────────────────────────────────────────────────────────────────────────────

def has_stress(frames):
    return all(a.calc.results.get("stress") is not None for a in frames)


def make_input(model, updates, batch, lr, stress, frozen=False, seed=1):
    """input.yaml for gracemaker."""
    loss = ["energy: {weight: 16, type: huber, delta: 0.01}", "forces: {weight: 32, type: huber, delta: 0.01}"]
    if stress:
        loss.append("stress: {weight: 128, type: huber, delta: 0.01}")
    trainable = ""
    if frozen:
        # GRACE-2L-OAM and other older models call their readout I0 and I_out
        layers = {"1L": ["rho"], "2L": ["I2", "rho", "I1", "I0", "I_out"], "3L": ["rho1", "rho2", "rho3", "eq1", "eq2"]}
        names = next((v for k, v in layers.items() if k in model), None)
        if not names:
            raise ValueError("--frozen works with 1L, 2L and 3L models only")
        names = [n + "/reducing_" for n in names]
        trainable = f"\n  trainable_variable_names: [{', '.join(names)}]"
    return f"""seed: {seed}
cutoff: n/a                # taken from the model
data:
  filename: train.extxyz
  test_filename: val.extxyz    # picks the best checkpoint; test.extxyz is never shown
  reference_energy: 0
potential:
  finetune_foundation_model: {model}
  reduce_elements: True
  shift: auto              # energy per element: your POTCARs against the foundation model
fit:
  loss: {{{', '.join(loss)}}}
  target_total_updates: {updates}
  optimizer: Adam
  opt_params: {{learning_rate: {lr}, use_ema: True, ema_momentum: 0.99, weight_decay: null, clipnorm: 1.0}}
  scheduler: cosine_decay
  scheduler_params: {{minimum_learning_rate: {lr / 12:.3g}}}
  compute_convex_hull: False
  batch_size: {batch}
  test_batch_size: {batch}
  jit_compile: True
  eval_init_stats: True
  reset_epoch_and_step: True
  checkpoint_freq: 5
  progressbar: False
  train_shuffle: True{trainable}
"""


def element_shift(frames, energies):
    """Least-squares energy per element between the labels and `energies` (eV)."""
    elements = sorted({s for a in frames for s in a.symbols})
    N = np.array([[list(a.symbols).count(e) for e in elements] for a in frames], dtype=float)
    d = np.array([a.calc.results["energy"] for a in frames]) - energies
    return dict(zip(elements, np.linalg.lstsq(N, d, rcond=None)[0]))


def predict(frames, calc, stress):
    out = []
    for a in frames:
        b = a.copy()
        b.calc = calc
        out.append((b.get_potential_energy(), b.get_forces(), b.get_stress() if stress else None))
    return out


def errors(frames, predicted, shift=None):
    """RMSE of energy (meV/atom), force components (eV/Å) and stress (GPa)."""
    e = [(p[0] + sum((shift or {}).get(s, 0) for s in a.symbols) - a.calc.results["energy"]) / len(a)
         for a, p in zip(frames, predicted)]
    f = np.concatenate([(p[1] - a.calc.results["forces"]).ravel() for a, p in zip(frames, predicted)])
    r = {"energy": 1e3 * np.sqrt(np.mean(np.square(e))), "forces": np.sqrt(np.mean(f**2))}
    if predicted[0][2] is not None:
        s = np.concatenate([p[2] - a.calc.results["stress"] for a, p in zip(frames, predicted)])
        r["stress"] = np.sqrt(np.mean(s**2)) / units.GPa
    return r


def verdict(before, after):
    """One sentence on the test errors."""
    e, f = after["energy"] / before["energy"], after["forces"] / before["forces"]
    if f < 0.9 and e < 1.1:
        return f"Fine-tuning helped: the force error on unseen runs is {1 / f:.1f} times smaller."
    if f > 1.1 or e > 1.5:
        return "Fine-tuning made the model WORSE on unseen runs. Keep the foundation model, and add more varied data."
    return "Fine-tuning made little difference on unseen runs. The foundation model may be good enough for them."


def evaluate(out, model):
    frames = {k: read(os.path.join(out, k + ".extxyz"), index=":") for k in ("train", "test")}
    tuned = os.path.join(out, "seed", "1", "final_model")
    if not os.path.isdir(tuned):
        raise ValueError(f"{tuned} not found; train first")
    stress = has_stress(frames["train"] + frames["test"])
    base = load_calculator(model)
    shift = element_shift(frames["train"], np.array([p[0] for p in predict(frames["train"], base, False)]))
    before = errors(frames["test"], predict(frames["test"], base, stress), shift)
    after = errors(frames["test"], predict(frames["test"], load_calculator(tuned), stress))
    unit = {"energy": "meV/atom", "forces": "eV/Å", "stress": "GPa"}
    lines = [f"Errors on {len(frames['test'])} test frames, not used in training (RMSE)", "",
             f"{'':10s}{model:>28s}{'fine-tuned':>14s}"]
    lines += [f"{k:10s}{before[k]:28.4g}{after[k]:14.4g}  {unit[k]}" for k in before]
    lines += ["", "The energies of the foundation model include the best constant per element: "
              + ", ".join(f"{k} {v:+.3f} eV" for k, v in shift.items()), "",
              verdict(before, after), f"Use it with --model {tuned}"]
    text = "\n".join(lines)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    return before, after


def train(out):
    here = os.path.join(os.path.dirname(sys.executable), "gracemaker")
    exe = here if os.path.exists(here) else shutil.which("gracemaker")
    if not exe:
        raise ValueError("gracemaker not found; it comes with tensorpotential")
    print(f"Training; progress in {out}/seed/1/log.txt")
    with open(os.path.join(out, "gracemaker.log"), "w", encoding="utf-8") as log:
        code = subprocess.run([exe, "input.yaml"], cwd=out, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        with open(os.path.join(out, "gracemaker.log"), encoding="utf-8", errors="replace") as log:
            tail = log.read()[-1500:]
        hint = "\nThe GPU ran out of memory: lower --batch" if "RESOURCE_EXHAUSTED" in tail or "OOM" in tail else ""
        if "ConcatV2" in tail and "N=0" in tail:
            hint = "\n--frozen found no readout weights in this model; train without it"
        raise ValueError(f"gracemaker failed:\n{tail}{hint}")


def main():
    p = argparse.ArgumentParser(description="Fine-tune a GRACE model on VASP runs and test it on runs it never saw.")
    p.add_argument("--data", nargs="+", default=[], help="Folders with vasprun.xml files (searched recursively), or files.")
    p.add_argument("--out", default="finetune", help="Output folder (default: finetune).")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Foundation model to start from (default: {DEFAULT_MODEL}).")
    p.add_argument("--updates", type=int, default=5000, help="Gradient updates (default: 5000).")
    p.add_argument("--batch", type=int, default=4, help="Structures per update (default: 4). Lower it if the GPU runs out of memory.")
    p.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate (default: 5e-4).")
    p.add_argument("--frozen", action="store_true", help="Train the readout only: safer with very little data.")
    p.add_argument("--per_run", type=int, default=50, help="Most frames taken from one run, evenly spaced (default: 50).")
    p.add_argument("--fmax", type=float, default=30.0, help="Drop frames with a larger force, eV/Å (default: 30).")
    p.add_argument("--seed", type=int, default=1, help="Seed of the split (default: 1).")
    p.add_argument("--allow_mixed", action="store_true", help="Accept runs with different ENCUT, functional or POTCAR.")
    p.add_argument("--dry_run", action="store_true", help="Check the data and write the inputs, without training.")
    p.add_argument("--evaluate", action="store_true", help="Only compare the models of a finished training in --out.")
    args = p.parse_args()
    try:
        if args.evaluate:
            evaluate(args.out, args.model)
            return
        if not args.data:
            p.error("--data is needed")
        if os.path.exists(os.path.join(args.out, "seed")):
            raise ValueError(f"{args.out}/ already holds a training; choose another --out")
        prepare(args)
        if args.dry_run:
            print(f"\nTo train: cd {args.out} && gracemaker input.yaml\n"
                  f"Then:     grace-finetune --out {args.out} --model {args.model} --evaluate")
            return
        train(args.out)
        evaluate(args.out, args.model)
    except ValueError as err:
        print(f"Error: {err}"); sys.exit(1)


def prepare(args):
    runs = collect(args.data, args.fmax, args.per_run)
    if not runs:
        raise ValueError("no vasprun.xml or .extxyz found in " + ", ".join(args.data))
    used = [r for r in runs if r.frames]
    fatal, minor = differences(runs)
    if fatal and not args.allow_mixed:
        raise ValueError("energies of these runs cannot be compared:\n  " + "\n  ".join(fatal)
                         + "\nRepeat the odd runs, leave them out, or force it with --allow_mixed")
    if not used:
        raise ValueError("no usable frames: " + "; ".join(f"{r.name}: {r.dropped}" for r in runs[:5]))
    sets, where, warning = split(used, args.seed)
    os.makedirs(args.out, exist_ok=True)
    for name, frames in sets.items():
        write(os.path.join(args.out, name + ".extxyz"), frames, format="extxyz")
    stress = all(has_stress(f) for f in sets.values())
    with open(os.path.join(args.out, "input.yaml"), "w", encoding="utf-8") as f:
        f.write(make_input(args.model, args.updates, args.batch, args.lr, stress, args.frozen))
    place = dict(zip([r.name for r in used], where))
    lines = [f"{place.get(r.name, 'unused'):12s}{len(r.frames):5d} frames  {r.name}"
             + ("   dropped: " + ", ".join(f"{n} {why}" for why, n in r.dropped.items()) if r.dropped else "") for r in runs]
    lines += ["", ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + " frames; stress " + ("used" if stress else "not used")]
    lines += ["WARNING: " + w for w in ([warning] if warning else []) + fatal + minor]
    if len(sets["train"]) < 20:
        lines.append(f"WARNING: only {len(sets['train'])} training frames")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "data_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
