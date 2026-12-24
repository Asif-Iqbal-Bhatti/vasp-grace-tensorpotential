[← All guides](README.md) · [Main page](../../README.md)

# Crystals whose order is in the motion

A crystal is defined by where its atoms sit. In 2016 [Boyle, Khoo and Smith](https://arxiv.org/abs/1407.5876) described another kind of order on paper: things that move so well in step that the *motion* has more symmetry than any photograph of it. They found it for satellites, called it a choreographic crystal, and left open whether matter does it.

`grace-choreography` finds such dances among the vibrations of cubic crystals, and tells you how long each one lasts, how to start it with light and how to see it.

```bash
grace-choreography --sites                       # where to look: no structure, no model
grace-choreography --poscar pyrite.vasp          # the dances of one crystal
grace-choreography --poscar pyrite.vasp --lifetime
```

```
Dance at 305.0 cm⁻¹ (9.14 THz)
  The motion keeps all 24 operations of the crystal (0 with time reversed); its best snapshot keeps 8.
  S: 8 atoms, 100 % of the motion, perfect circles, score 3
  Forwards: these atoms turn right-handed about [1 1 1], [1 -1 -1], [-1 1 -1] or [-1 -1 1].
  The angular momenta cancel, with the pattern of magnetic space group 205.33. If the crystal has
  this magnetic order, symmetry lets the sense of the dance favour one of its two domains.
  Start: two short laser pulses along z, 18 fs apart (1/6 round), the first polarized along x,
  the second along y; 100 % of the pair runs forwards. The other order runs it backwards.
  See: the Bragg peaks (3 3 2), (3 2 3), (2 3 3) change in turn, by up to 11 % for a motion
  of 0.01 Å, a third of a round apart.
```

![Left: the circles of the sulfur atoms in pyrite with their angular momenta; the iron atoms stand still. Right: three Bragg peaks that brighten one after the other during one round](../assets/choreography.png)

## What it finds

**The dance.** The atoms circle around all four threefold axes of the cube at once. Do any symmetry operation of the crystal, and you get the same motion, only earlier, later or backwards. Each atom turns, but all rotations together cancel.

**It is common.** Atoms on a threefold axis always have such dances, unless several of these axes meet at the atom: one dance for every four of these atoms in the primitive cell. All 36 cubic space groups have sites like that; `--sites` lists the 67 kinds.

**The score** is the number of symmetry operations per dancing atom, the "choreography" of the paper. For satellites the highest is 12. Crystals reach 12 at five sites in three space groups:

| Space group | Sites | Example |
|---|---|---|
| Pn-3m | 4b, 4c | Cu in Cu₂O |
| Fd-3m | 16c, 16d | Al in the spinel MgAl₂O₄, both metals in pyrochlores |
| Im-3m | 8c | |

In Cu₂O the four copper atoms trace exactly the orbits of the paper's four satellites. This follows from symmetry; no model is needed for it.

**Light decides the sense.** A pulse polarized along x and a second one along y, 1/6 of a round later, start the dance forwards in every cubic crystal whose dance light can reach. The other order starts it backwards. This follows from symmetry alone.

**A link to magnetism.** The turning atoms have the pattern of a magnet in which all moments cancel. Some crystals have exactly this magnetic order: MnTe₂, which has the structure of pyrite ([Pa-3, 205.33](https://www.cryst.ehu.es/magndata/index.php?index=0.20)), and pyrochlores with all-in-all-out order. In these crystals symmetry lets a dance favour one of the two magnetic domains, and the backward dance the other one. The tool does not compute how strong this effect is. Crystals without magnetic order, such as pyrite itself, have no such domains.

## How long does it last?

One round is one period. `--lifetime` gives the rounds until the motion has faded to 1/e.

| Crystal | Dance (cm⁻¹) | Can light start it? | 0 K | 77 K | 300 K |
|---|---|---|---|---|---|
| Pyrite FeS₂ | 213 | No | over 5000 | 2800 | 300 |
| | 305 | Yes | 820 | 610 | 190 |
| | 334 | No | 900 | 740 | 280 |
| Spinel MgAl₂O₄ | 372 | No | 770 | 480 | 50 |
| | 382 | Yes | 360 | 300 | 35 |
| | 572 | No | 60 | 60 | 30 |
| Cu₂O | 80 | No | 330 | 80 | 18 |

Calculated with `GRACE-2L-OMAT-large-ft-E`. Defects, isotopes, electrons and spins are not included; they shorten the dance.

**Long lifetimes are not confirmed by experiment.** The Raman line of the 305 cm⁻¹ dance of pyrite has a [measured width](https://doi.org/10.3390/min12030332) of about 3.0 cm⁻¹ at 113 K and 3.5 cm⁻¹ at 300 K (read from Figure 6). This includes the blur of the instrument and defects, and the calculated widths are 0.2 and 0.5 cm⁻¹. So the measurement guarantees only about 30 rounds; the hundreds of rounds above are a prediction.

**How far can you trust them?**

- **The method:** for the optical phonon of silicon, with the same forces, the widths agree with [phono3py](https://phonopy.github.io/phono3py/) within 4 %.
- **The forces:** GRACE makes these modes too soft. The dance of pyrite that light can start comes out at 305 cm⁻¹ and is [measured at 344](https://doi.org/10.3390/min12030332). For Cu₂O, `GRACE-2L-OMAT-large-ft-E` and `GRACE-3L-OMAT-large` differ by a factor of about three at 0 K. Errors of the forces can make the rounds too many or too few.
- **Magnets:** the model knows nothing about spins. For MnTe₂ it gives a lattice constant 2.7 % too small and 82 cm⁻¹ instead of the [measured 108](https://arxiv.org/abs/2611.33156). The tool warns when the lattice constant is off by more than 2 %.
- **Not affected by the model:** which dances exist, their score, the way to start them, and the magnetic symmetry.

## What is known, and what is done here

| Already published | By |
|---|---|
| Choreographic crystals, and the remark that ordinary vibrations can be seen as such | [Boyle, Khoo and Smith 2016](https://arxiv.org/abs/1407.5876), [interview](https://phys.org/news/2016-01-animated-crystal.html) |
| Such periodic motions also exist at finite strength (`--strength` follows them with GRACE) | [Montaldi, Roberts and Stewart 1988](https://doi.org/10.1098/rsta.1988.0053) |
| The two senses of the E vibrations of cubic CoSi, told apart with circularly polarized light | [arXiv:2606.06909](https://arxiv.org/abs/2606.06909) (2026) |
| Two driven Eg vibrations, out of step, select the sign of a hidden magnetic (octupolar) order, in simulations | [Hart et al. 2025](https://doi.org/10.1103/1rmw-pd6n) |
| Atoms that turn in opposite senses act on an antiferromagnet; circular phonons move its domain walls | [Das et al. 2026](https://arxiv.org/abs/2605.08490), [Bilyk et al. 2026](https://arxiv.org/abs/2609.23563) |

What we did not find published: the list of the 67 kinds of sites with their scores, and a tool that searches real crystals for these dances. Our search was short. If you know earlier work, please open an issue.

## Limits

- Cubic crystals only. In other crystals a circular vibration can carry a net rotation: use [`grace-chiral-phonons`](phonons.md).
- Vibrations with the same phase in every cell (Γ) only.
- The two pulses also start other vibrations, such as breathing modes. Each pulse must be shorter than the delay between them, 1/6 of a round. For pyrite that is about 16 fs.
- Vibrations in which the atoms move on lines, as in the chains of Cr₃Si, can keep all operations as well. The tool counts them but does not describe them.
- A "silent" dance cannot be started by these pulses or by infrared light.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--sites` | Off | List the sites of all cubic space groups and stop |
| `--lifetime` | Off | Rounds until the dance has faded. Needs phonopy |
| `--temperature` | 0 77 300 | In K, for `--lifetime` |
| `--supercell`, `--mesh` | About 10 Å, 12 | Accuracy of `--lifetime` |
| `--strength` | Off | Follow each dance for ten rounds with this amplitude in Å |
| `--no_relax` | Off | Keep the structure as it is |
| `--model` | `GRACE-2L-OMAT-large-ft-E` | Any GRACE model |

## Files

`choreography_summary.txt` (everything printed), `choreography.dat` (circle and angular momentum of each atom), `choreography.png` (the figure), `choreography_*.xyz` (one round as a movie, for OVITO or ASE).
