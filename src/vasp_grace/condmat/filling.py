"""
filling.py

Can a nonmagnetic crystal be a band insulator, given its space group and
electron count? Needs only numpy and spglib.

The rule
--------
Watanabe, Po, Zaletel and Vishwanath, "Filling-Enforced Gaplessness in Band
Structures of the 230 Space Groups", PRL 117, 096404 (2016), Tables I, S1 and S2
(arXiv:1603.05646). With time-reversal symmetry, a band insulator with ν
electrons per primitive cell exists only for ν in a set S_G fixed by the space
group G. For 226 groups S_G = {m, 2m, 3m, ...} with m = 2 × the smallest Wyckoff
multiplicity per primitive cell. Four groups (199, 214, 220, 230) also lose a
few small fillings, and which ones depends on spin-orbit coupling.

A forbidden ν rules out a band insulator. An allowed ν does not guarantee one.
The rule does not cover magnetic order or strong correlation (Mott insulators).

Electron count
--------------
ν counts all electrons (the sum of atomic numbers). Closed cores add an allowed
filling of the same crystal, so this agrees with the valence count, except that
in the four groups above it can hide one of the few small excluded fillings.
"""

import numpy as np
import spglib

# Space groups with m > 2 (Table S1). Groups not listed have m = 2.
_M = {
    4: (4, 7, 9, 11, 13, 14, 15, 17, 18, 20, 24, 26, 27, 28, 30, 31, 32, 34, 36, 37,
        39, 40, 41, 43, 45, 46, 48, 49, 50, 51, 53, 55, 58, 59, 63, 64, 66, 67, 68,
        70, 72, 74, 77, 80, 84, 85, 86, 88, 90, 93, 94, 98, 100, 101, 102, 103, 104,
        105, 108, 109, 112, 113, 114, 116, 117, 118, 120, 122, 124, 125, 126, 127,
        128, 129, 131, 132, 134, 136, 137, 140, 141, 158, 159, 161, 163, 165, 167,
        173, 176, 182, 184, 185, 186, 188, 190, 192, 193, 194, 199, 201, 203, 208,
        210, 214, 218, 219, 220, 222, 223, 224, 226, 227),
    6: (144, 145, 151, 152, 153, 154, 171, 172, 180, 181),
    8: (19, 29, 33, 52, 54, 56, 57, 60, 61, 62, 73, 76, 78, 91, 92, 95, 96, 106, 110,
        130, 133, 135, 138, 142, 198, 205, 206, 212, 213, 228, 230),
    12: (169, 170, 178, 179),
}
FILLING_UNIT = {sg: m for m, groups in _M.items() for sg in groups}

# Multiples of m that are still forbidden (Table I)
EXCLUDED = {
    "soc": {220: (4,)},
    "spinless": {199: (4,), 214: (4,), 220: (4, 8, 20), 230: (8,)},
}


def allowed_filling(sg_number, nu, mode="soc"):
    """
    True if a time-reversal-symmetric band insulator with `nu` electrons per
    primitive cell is possible in space group `sg_number`. mode="soc" includes
    spin-orbit coupling; mode="spinless" neglects it (`nu` still counts both spins).
    """
    if not 1 <= sg_number <= 230:
        raise ValueError(f"space group number must be 1-230, got {sg_number}")
    m = FILLING_UNIT.get(sg_number, 2)
    return nu > 0 and nu % m == 0 and nu not in EXCLUDED[mode].get(sg_number, ())


def rule_text(sg_number, mode="soc"):
    """The allowed set in words, e.g. '8n' or '4n except 4'."""
    text = f"{FILLING_UNIT.get(sg_number, 2)}n"
    excluded = EXCLUDED[mode].get(sg_number, ())
    return text + (f" except {', '.join(map(str, excluded))}" if excluded else "")


def _group_and_filling(atoms, symprec):
    """(space group number, symbol, electrons per primitive cell) or None."""
    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if ds is None:
        return None
    n_primitive_cells = len(atoms) / len(np.unique(ds.mapping_to_primitive))
    return int(ds.number), str(ds.international), int(round(atoms.numbers.sum() / n_primitive_cells))


def _verdict(sg, nu, mode):
    if nu % 2:
        return "odd_filling"
    return "allowed" if allowed_filling(sg, nu, mode) else "symmetry_enforced"


def check_filling(atoms, symprec=1e-3, mode="soc"):
    """
    Apply the rule to an ASE Atoms object. Returns None if spglib finds no space
    group, else a dict whose "verdict" is
        allowed            symmetry permits a band insulator
        odd_filling        odd electron count: gapless in any space group
        symmetry_enforced  even count, but forbidden by this space group
    `symprec_sensitive` and `verdict_sensitive` say whether the space group or the
    verdict changes when the tolerance is 10 times tighter or looser.
    """
    found = _group_and_filling(atoms, symprec)
    if found is None:
        return None
    sg, symbol, nu = found
    verdict = _verdict(sg, nu, mode)
    others = [o for o in (_group_and_filling(atoms, symprec * f) for f in (0.1, 10)) if o]
    rule = rule_text(sg, mode)
    why = {
        "allowed": f"ν = {nu} is in the allowed set {rule}: a band insulator is possible, not guaranteed.",
        "odd_filling": f"ν = {nu} is odd: a nonmagnetic band insulator is impossible.",
        "symmetry_enforced": f"ν = {nu} is not in the allowed set {rule}: symmetry forces the bands to touch.",
    }[verdict]
    return {
        "sg_number": sg,
        "sg_symbol": symbol,
        "nu": nu,
        "allowed_rule": rule,
        "verdict": verdict,
        "can_be_insulator": verdict == "allowed",
        "symprec_sensitive": any(o[0] != sg for o in others),
        "verdict_sensitive": any(_verdict(o[0], o[2], mode) != verdict for o in others),
        "explanation": why,
    }
