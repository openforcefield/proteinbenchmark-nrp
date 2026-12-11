#!/usr/bin/env python
"""Confirm the threonine of Cyclo-(TVGGVG) is biological L-threonine throughout.

L-threonine is (2S,3R): C-alpha is S and C-beta is R. Both centres are assigned
from the geometry of every frame of every replica of the bottom-rung HREX
trajectories. Classical MD cannot invert a stereocentre, so the answer should be
(2S,3R) in the first frame and identical in all 50002 of them; anything else is
a defect in the system setup or the integrator, not a physical event.

The R/S convention used here is checked against RDKit's CIP labeller on a
freshly embedded L-threonine before the trajectories are touched, so a mistake
in the priority tables or in the sign convention fails loudly and immediately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeAlias

import mdtraj
import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler

Handedness: TypeAlias = Literal["R", "S"]
Coordinates: TypeAlias = NDArray[np.float64]  # (n_frames, 3)

TRAJECTORIES = Path(__file__).parent / "results/3.0.0a0-OPC3/TVGGVG"
THREONINE = 0  # residue index of the threonine in the reindexed topology

# CIP priorities, highest first, for the two threonine stereocentres:
#   C-alpha:  N (Z=7) > carbonyl C, duplicated (O, O, N) > C-beta (O, C, H) > HA
#   C-beta:   OG1 (Z=8) > C-alpha (N, C, H) > CG2 (H, H, H) > HB
# The lowest-priority substituent is omitted: it necessarily points opposite the
# other three, so the three listed here fix the handedness on their own.
ALPHA_PRIORITIES = ("N", "C", "CB")
BETA_PRIORITIES = ("OG1", "CA", "CG2")

L_THREONINE = "N[C@@H]([C@H](O)C)C(=O)O"
#              0  1     2   3 4  5  6 7   <- atom indices, used by the self-test


def handedness(centre: Coordinates, substituents: tuple[Coordinates, ...]) -> NDArray[np.str_]:
    """Assign R or S to a tetrahedral centre in each frame from its geometry.

    ``substituents`` holds the coordinates of the three highest-CIP-priority
    substituents, highest first.

    The scalar triple product of the three substituent vectors is positive when
    they form a right-handed set, which is exactly what an observer looking down
    the omitted lowest-priority bond sees as anticlockwise 1 -> 2 -> 3, i.e. S.
    """
    first, second, third = (bonded - centre for bonded in substituents)
    triple_product = np.einsum("fi,fi->f", np.cross(first, second), third)
    return np.where(triple_product > 0, "S", "R")


def check_convention_against_rdkit() -> None:
    """Fail unless this module's conventions reproduce (2S,3R) for L-threonine."""
    molecule = Chem.AddHs(Chem.MolFromSmiles(L_THREONINE))
    AllChem.EmbedMolecule(molecule, randomSeed=0xF00D)
    rdCIPLabeler.AssignCIPLabels(molecule)

    alpha, beta = molecule.GetAtomWithIdx(1), molecule.GetAtomWithIdx(2)
    labelled = (alpha.GetProp("_CIPCode"), beta.GetProp("_CIPCode"))
    assert labelled == ("S", "R"), f"{L_THREONINE} is not L-threonine: RDKit says {labelled}"

    # (n_atoms, 3) -> (n_atoms, 1, 3) so each atom's row is a one-frame trajectory
    position = molecule.GetConformer().GetPositions()[:, None, :]
    geometric = (
        handedness(position[1], (position[0], position[5], position[2]))[0],
        handedness(position[2], (position[3], position[1], position[4]))[0],
    )
    assert geometric == labelled, f"triple-product convention gives {geometric}, not {labelled}"


def threonine_handedness(
    trajectory: mdtraj.Trajectory,
) -> tuple[NDArray[np.str_], NDArray[np.str_]]:
    """Per-frame R/S labels for the threonine's C-alpha and C-beta."""

    def atom(name: str) -> Coordinates:
        (index,) = trajectory.topology.select(f"resid {THREONINE} and name {name}")
        return trajectory.xyz[:, index, :]

    return (
        handedness(atom("CA"), tuple(atom(name) for name in ALPHA_PRIORITIES)),
        handedness(atom("CB"), tuple(atom(name) for name in BETA_PRIORITIES)),
    )


def main() -> None:
    check_convention_against_rdkit()
    print("Convention verified against RDKit CIP labels: L-threonine is (2S,3R)\n")

    for dcd in sorted(TRAJECTORIES.glob("replica-*/*-storage.aligned.reindexed.dcd")):
        trajectory = mdtraj.load(str(dcd), top=str(dcd.with_suffix(".pdb")))
        alpha, beta = threonine_handedness(trajectory)

        stereoisomers, counts = np.unique(
            np.char.add(np.char.add("2", alpha), np.char.add(",3", beta)),
            return_counts=True,
        )
        first = f"2{alpha[0]},3{beta[0]}"
        census = ", ".join(f"{name} x{count}" for name, count in zip(stereoisomers, counts))

        print(f"{dcd.parent.name}: {trajectory.n_frames} frames")
        print(f"  starts as ({first}) {'-- L-threonine' if first == '2S,3R' else '-- NOT L!'}")
        print(f"  observed:  {census}")
        if tuple(stereoisomers) == ("2S,3R",):
            print("  L-threonine in every frame\n")
        else:
            inverted = np.flatnonzero((alpha != "S") | (beta != "R"))
            print(f"  INVERSION in {inverted.size} frames, first at frame {inverted[0]}\n")


if __name__ == "__main__":
    main()
