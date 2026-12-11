"""Utilities for working with spglib to check cell information."""

import functools
import json
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt
import spglib as spg

from .cards import as_element


class WyckoffSymmetries(TypedDict):
    multiplicity: int
    """Number of symmetry-equivalent locations."""
    symmetry: str
    """Site symmetry symbol."""
    coordinates: list[list[str]]
    """List of lists of coordinates, e.g. ``[["1/3", "2/3", "z"], ["2/3", "1/3", "z+1/2"]]``"""


class WyckoffData(TypedDict):
    hermann_mauguin: str
    """Space group name in Hermann-Mauguin representation."""
    international: str
    """International number for the space group."""
    symmetries: dict[str, WyckoffSymmetries]
    """Dict mapping a Wyckoff letter to its data for this space group."""


def _wyckoff_data(fpath: Path) -> dict[int, WyckoffData]:
    """Returns a mapping from Hall number to the Wyckoff data for that space group."""
    with open(fpath, "r") as file:
        wyckoff_data = {int(k): v for k, v in json.load(file).items()}
    return wyckoff_data


_WYCKOFF_DATA = _wyckoff_data(
    (Path(__file__) / "../crystal_data/WyckoffData.json").resolve()
)


def _get_cell(
    lat_vec: npt.NDArray[np.float64],
    coords: npt.NDArray[np.float64],
    atoms: list[str],
):
    # Some files only seem to report 5 decimals, which rounds 2/3 to 0.66667
    # and messes up symmetry detection, so we use a slightly looser tolerance.
    return spg.cell.refine_cell(
        (
            lat_vec,
            np.dot(coords, np.linalg.inv(lat_vec)),
            [as_element(e).number for e in atoms],
        ),
        symprec=1e-4,
    )


type LatticeSystem = Literal[
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
]


def get_lattice_system(pointgroup: str) -> LatticeSystem:
    match pointgroup.lower():
        case "1" | "-1":
            return "triclinic"
        case "2" | "m" | "2/m":
            return "monoclinic"
        case "222" | "mm2" | "mmm":
            return "orthorhombic"
        case "4" | "-4" | "4/m" | "422" | "4mm" | "-42m" | "4/mmm":
            return "tetragonal"
        case "3" | "-3" | "32" | "3m" | "-3m":
            return "trigonal"
        case "6" | "-6" | "6/m" | "622" | "6mm" | "-6m2" | "6/mmm":
            return "hexagonal"
        case "23" | "m-3" | "432" | "-43m" | "m-3m":
            return "cubic"
        case _:
            msg = f"Unrecognized point group {pointgroup}!"
            raise ValueError(msg)


WyckoffPositions = TypedDict(
    "WyckoffPositions",
    {
        "letter": str,
        "coords": npt.NDArray[np.float64],
    },
)

ExtraSpgInfo = TypedDict(
    "ExtraSpgInfo",
    {
        "centering": Literal["P", "A", "B", "C", "I", "F"] | None,
        "rhombohedral": bool,
        "unique_b": bool,
        "origin_choice": Literal[1, 2],
        "dataset": spg.SpglibDataset,
        "intl": str,
    },
)


def get_spacegroup_info(
    lat_vec: npt.NDArray[np.float64],
    coords: npt.NDArray[np.float64],
    atoms: list[str],
    hall_number: int = 0,
) -> tuple[dict[str, WyckoffPositions], list[str], LatticeSystem, ExtraSpgInfo]:
    warnings = []
    cell = _get_cell(lat_vec, coords, atoms)
    dataset = spg.spg.get_symmetry_dataset(
        cell=cell,
        symprec=1e-5,
        hall_number=hall_number,
    )
    if dataset is None:
        warnings.append(
            "No dataset could be found! Are there translationally equivalent atoms?"
        )
        return {}, warnings
    elif dataset.hall_number != hall_number:
        warnings.append(
            f"Provided Hall number {hall_number} "
            f"does not match detected Hall number {dataset.hall_number}! "
            "Using detected Hall number."
        )

    extra_info = ExtraSpgInfo(
        centering=dataset.hall.lstrip("-")[0].upper(),
        rhombohedral=True,
        unique_b=False,
        origin_choice=1,
        dataset=dataset,
        intl=_WYCKOFF_DATA[dataset.hall_number]["international"],
    )
    lattice_system = get_lattice_system(dataset.pointgroup)
    if lattice_system in {"hexagonal", "trigonal"}:
        extra_info["rhombohedral"] = (
            lattice_system != "hexagonal" and "H" not in dataset.choice
        )
    elif lattice_system == "monoclinic":
        choice = dataset.choice
        extra_info["unique_b"] = "b" in choice
        if "a" in choice:
            warnings.append(
                f"The choice {choice!r} indicates unique axis 'a', which may not "
                "be supported by Quantum ESPRESSO! Defaulting to unique axis 'c'."
            )
        if "-" in choice:
            warnings.append(
                f"The choice {choice!r} indicates an inverted unique axis. "
                "This may not work with Quantum ESPRESSO!"
            )
    elif lattice_system in {"orthorhombic", "tetragonal", "cubic"}:
        extra_info["origin_choice"] = 2 if "2" in dataset.choice else 1

    sites = sorted(
        set(zip(atoms, dataset.wyckoffs, strict=True)), key=lambda x: atoms.index(x[0])
    )
    # Refined coordinates in unit of the lattice vectors
    ref_coords = cell[1]
    output = {}
    for idx, (atom, wyck_lett) in enumerate(sites):
        sym_info = _WYCKOFF_DATA[dataset.hall_number]["symmetries"][wyck_lett]
        required_coords = []
        for coord in functools.reduce(lambda x, y: x + y, sym_info["coordinates"]):
            required_coords.extend([i for i, c in enumerate("xyz") if c in coord])
        required_coords = sorted(set(required_coords))
        out_coords = np.full_like(ref_coords[idx], np.nan)
        # Replace values with nan where they are not necessary.
        # This helps identify them later when we go to write the card
        out_coords[required_coords] = ref_coords[idx][required_coords]
        output[atom] = {
            "letter": f"{sym_info['multiplicity']}{wyck_lett}",
            "coords": out_coords,
        }
    return output, warnings, lattice_system, extra_info
