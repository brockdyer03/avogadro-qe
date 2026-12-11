from __future__ import annotations

import traceback as tb
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from itertools import batched
from os import PathLike
from pathlib import Path
from textwrap import dedent, indent
from types import MappingProxyType
from typing import ClassVar, Literal, Self, overload

import numpy as np
import numpy.typing as npt
from quadrupole import Element

type AtomicPositionsSpecifier = Literal[
    "alat",
    "bohr",
    "angstrom",
    "crystal",
    "crystal_sg",
]
type KPointsSpecifier = Literal[
    "tpiba",
    "crystal",
    "tpiba_b",
    "crystal_b",
    "tpiba_c",
    "crystal_c",
    "automatic",
    "gamma",
]
type ConstraintName = Literal[
    "type_coord",
    "atom_coord",
    "distance",
    "planar_angle",
    "torsional_angle",
    "bennett_proj",
    "potential_wall",
]
type CellParametersSpecifier = Literal["alat", "bohr", "angstrom"]
type SolventsSpecifier = Literal["1/cell", "mol/l", "g/cm^3"]
type HubbardSpecifier = Literal["atomic", "ortho-atomic", "norm-atomic", "wf", "pseudo"]
type HubbardInteraction = Literal["U", "ALPHA", "J0", "J", "B", "E2", "E3", "V"]

BOHR_RADIUS_ANG = 0.529177210544


def bohr_to_ang[T: float | npt.NDArray[np.floating]](val: T) -> T:
    return val * BOHR_RADIUS_ANG


def ang_to_bohr[T: float | npt.NDArray[np.floating]](val: T) -> T:
    return val / BOHR_RADIUS_ANG


def _kaxes(lat_vec: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """K-space unit cell axes. ``lat_vec`` are converted to bohr internally."""
    return 2 * np.pi * np.linalg.inv(ang_to_bohr(lat_vec)).T


def as_element(value: str | int | Element) -> Element:
    if isinstance(value, Element):
        return value
    elif isinstance(value, int | np.integer):
        if value > 118:
            msg = (
                f"Element can not have an atomic number greater than 118 (has {value})!"
            )
            raise ValueError(msg)
        return Element(value)

    val_len = len(value)
    if "_" in value:  # H_1
        value = value.split("_", maxsplit=1)[0]
    elif "-" in value:  # H-1
        value = value.split("-", maxsplit=1)[0]
    elif val_len >= 2 and value[1:].isdigit():  # H1 / H10
        value = value[0:1]
    elif val_len >= 3 and value[2:].isdigit():  # He1 / He10
        value = value[0:2]

    return Element(value.title())


class CardBase(ABC):
    def post_process_read(self, **kwargs) -> None: ...

    @abstractmethod
    def write(self) -> str: ...

    def change_specifier(self, new_specifier: str, **kwargs) -> Self | None: ...


class AtomicSpecies(CardBase):
    name = "atomic_species"

    atoms: list[str]
    masses: dict[str, float]
    pseudos: dict[str, Path]

    def __init__(
        self,
        atoms: list[str],
        masses: dict[str, float],
        pseudos: dict[str, str | Path],
    ):
        species = set(atoms)
        if any(len(a) > 3 for a in species):
            msg = (
                "Atoms with labels longer than 3 characters are not allowed by QE!\n"
                f"Invalid Labels: {[a for a in species if len(a) > 3]}"
            )
            raise ValueError(msg)

        if species != set(masses) or species != set(pseudos):
            msg = (
                "Atoms, masses, and pseudos must all have the same atoms!\n"
                f"Atoms:   {species}\n"
                f"Masses:  {set(masses)}\n"
                f"Pseudos: {set(pseudos)}"
            )
            raise ValueError(msg)

        self.atoms = sorted(species, key=atoms.index)
        self.masses = dict(masses)
        self.pseudos = {atom: Path(pseudo) for atom, pseudo in pseudos.items()}

    def write(self) -> str:
        text = f"{self.name.upper()}\n"
        for at in self.atoms:
            text += f"    {at:2} {self.masses[at]:6} {self.pseudos[at].name}\n"

        return text + "\n"


class AtomicPositions(CardBase):
    name = "atomic_positions"

    valid_specifiers: tuple[AtomicPositionsSpecifier] = (
        "alat",
        "bohr",
        "angstrom",
        "crystal",
        "crystal_sg",
    )

    specifier: AtomicPositionsSpecifier
    atoms: list[str]
    positions: npt.NDArray[np.float64]
    force_multipliers: npt.NDArray[np.bool] | None
    wyckoff_letters: list[str] | None

    def __init__(
        self,
        specifier: AtomicPositionsSpecifier,
        atoms: list[str],
        positions: npt.ArrayLike[np.floating],
        force_multipliers: npt.ArrayLike[np.bool] | None = None,
        wyckoff_letters: list[str] | None = None,
    ):
        if not (wyckoff_letters is None or force_multipliers is None):
            msg = "Can not use force multipliers with Wyckoff letters!"
            raise ValueError(msg)

        self.specifier = specifier.lower()

        if self.specifier == "crystal_sg" and wyckoff_letters is None:
            msg = f"Must pass `wyckoff_letters` if {specifier=}!"
            raise ValueError(msg)
        elif wyckoff_letters is not None and self.specifier != "crystal_sg":
            msg = "Must pass `specifier='crystal_sg'` when supplying `wyckoff_letters`!"
            raise ValueError(msg)

        self.atoms = atoms

        if (lpos := len(positions)) != (lat := len(self.atoms)):
            msg = (
                "The position array must be the same length as the number of atoms!\n"
                f"There are {lpos} positions but {lat} atoms!"
            )
            raise ValueError(msg)

        self.positions = np.asarray(positions, dtype=np.float64)

        if force_multipliers is not None:
            if (lfor := len(force_multipliers)) != (lat := len(self.atoms)):
                msg = (
                    "The force multiplier array must be the same length as the number of atoms!\n"
                    f"There are {lfor} multipliers but {lat} atoms!"
                )
                raise ValueError(msg)
            force_multipliers = np.asarray(force_multipliers)

        self.force_multipliers = force_multipliers

        if wyckoff_letters is not None and (lwyck := len(wyckoff_letters)) != (
            lat := len(self.atoms)
        ):
            msg = (
                "There must be as many Wyckoff letters as atoms!\n"
                f"There are {lwyck} letters but {lat} atoms!"
            )
            raise ValueError(msg)

        self.wyckoff_letters = wyckoff_letters

    def write(self) -> str:
        text = f"{self.name.upper()} ({self.specifier})\n"
        lines = ""
        if self.specifier == "crystal_sg":
            for pos in self.positions:
                lines += " ".join(
                    f"{p:16.10f}" for p in pos if not np.isnan(p)
                ).rstrip()
                lines += "\n"
        else:
            for idx, pos in enumerate(self.positions):
                fmt = "16.10f"
                lines += f"{pos[0]:{fmt}} {pos[1]:{fmt}} {pos[2]:{fmt}}".rstrip()
                if self.force_multipliers is not None:
                    mult = self.force_multipliers[idx]
                    lines += f" {mult[0]:d} {mult[1]:d} {mult[2]:d}".rstrip()
                lines += "\n"
        lines = indent(dedent(lines), "   ")
        if self.specifier == "crystal_sg":
            for atom, letter, line in zip(
                self.atoms, self.wyckoff_letters, lines.splitlines(), strict=True
            ):
                text += f"    {atom:<3} {letter:>3} {line}".rstrip()
                text += "\n"
        else:
            for atom, line in zip(self.atoms, lines.splitlines(), strict=True):
                text += f"    {atom:<3} {line}\n"

        return text + "\n"

    def change_specifier(
        self,
        new_specifier: AtomicPositionsSpecifier,
        lat_vec: npt.NDArray[np.float64],
        alat: float,
    ) -> None:
        new_specifier = new_specifier.lower()

        pos = self.positions
        match self.specifier:  # Convert to bohr
            case "alat":
                pos *= alat
            case "bohr":
                pass
            case "angstrom":
                pos = ang_to_bohr(pos)
            case "crystal":
                pos = ang_to_bohr(np.dot(pos, lat_vec))

        match new_specifier:
            case "alat":
                pos /= alat
            case "bohr":
                pass
            case "angstrom":
                pos = bohr_to_ang(pos)
            case "crystal":
                pos = np.dot(bohr_to_ang(pos), np.linalg.inv(lat_vec))

        self.positions = pos
        self.specifier = new_specifier


class AtomicForces(CardBase):
    name = "atomic_forces"
    atoms: list[str]
    forces: npt.NDArray[np.float64]

    def __init__(self, atoms: list[str], forces: npt.ArrayLike[np.floating]) -> None:
        self.atoms = atoms
        self.forces = np.asarray(forces, dtype=float)

    def write(self) -> str:
        text = f"{self.name.upper()}\n"
        lines = ""
        for force in self.forces:
            fmt = "16.10f"
            lines += f"{force[0]:{fmt}} {force[1]:{fmt}} {force[2]:{fmt}}\n"
        lines = indent(dedent(lines), "   ")
        for atom, line in zip(self.atoms, lines.splitlines(), strict=True):
            text += f"    {atom:<2} {line}\n"

        return text + "\n"


class AtomicVelocities(CardBase):
    name = "atomic_velocities"
    atoms: list[str]
    velocities: npt.NDArray[np.float64]

    def __init__(
        self, atoms: list[str], velocities: npt.ArrayLike[np.floating]
    ) -> None:
        self.atoms = atoms
        self.velocities = np.asarray(velocities, dtype=float)

    def write(self) -> str:
        text = f"{self.name.upper()}\n"
        lines = ""
        for vel in self.velocities:
            fmt = "16.10f"
            lines += f"{vel[0]:{fmt}} {vel[1]:{fmt}} {vel[2]:{fmt}}\n"
        lines = indent(dedent(lines), "   ")
        for atom, line in zip(self.atoms, lines.splitlines(), strict=True):
            text += f"    {atom:<2} {line}\n"

        return text + "\n"


def kpoint_mesh(
    lat_vec: npt.NDArray[np.float64],
    dim: tuple[int, int, int],
    shift: tuple[float, float, float] = (0, 0, 0),
) -> npt.NDArray[np.float64]:
    """Create a Monkhorst-Pack kpoint mesh"""
    kaxes = _kaxes(lat_vec)
    kpts = np.fliplr(np.indices(reversed(dim)).reshape(len(dim), -1).T)
    kgrid = np.vecmat((kpts + np.asarray(shift)) / np.asarray(dim), kaxes)
    return kgrid / (2 * np.pi)


class KPoints(CardBase):
    name = "k_points"

    valid_specifiers: tuple[KPointsSpecifier] = (
        "tpiba",
        "crystal",
        "tpiba_b",
        "crystal_b",
        "tpiba_c",
        "crystal_c",
        "automatic",
        "gamma",
    )

    specifier: KPointsSpecifier
    kpoints: npt.NDArray[np.float64] | None
    weights: npt.NDArray[np.float64] | None
    grid: npt.NDArray[np.int64] | None
    shift: npt.NDArray[np.int64] | None

    @overload
    def __init__(self, specifier: Literal["gamma"]) -> None: ...
    @overload
    def __init__(
        self,
        specifier: Literal[
            "tpiba",
            "crystal",
            "tpiba_b",
            "crystal_b",
            "tpiba_c",
            "crystal_c",
        ],
        nkpoints: int | None,
        kpoints: npt.ArrayLike[np.floating],
        weights: npt.ArrayLike[np.floating],
    ) -> None: ...
    @overload
    def __init__(
        self,
        specifier: Literal["automatic"],
        grid: npt.ArrayLike[np.integer],
        shift: npt.ArrayLike[np.integer],
    ) -> None: ...

    def __init__(
        self,
        specifier: KPointsSpecifier,
        nkpoints: int | None = None,
        kpoints: npt.ArrayLike[np.floating] | None = None,
        weights: npt.ArrayLike[np.floating] | None = None,
        grid: npt.ArrayLike[np.integer] | None = None,
        shift: npt.ArrayLike[np.integer] | None = None,
    ) -> None:
        s_low = specifier.lower()
        if s_low not in KPoints.valid_specifiers:
            msg = (
                f"Specifier '{specifier}' is not known to Nexus!\n"
                f"Valid specifiers are {sorted(KPoints.valid_specifiers)}"
            )
            raise ValueError(msg)

        self.specifier = s_low
        self.kpoints = None
        self.weights = None
        self.grid = None
        self.shift = None
        if self.specifier == "gamma":
            pass
        elif self.specifier == "automatic":
            self.grid = np.asarray(grid, dtype=int)
            self.shift = np.asarray(shift, dtype=int)
        else:
            self.kpoints = np.asarray(kpoints, dtype=float)
            self.weights = np.asarray(weights, dtype=float)

    @property
    def nkpoints(self) -> int | None:
        if self.kpoints is not None:
            return self.kpoints.shape[0]
        elif self.grid is not None:
            return np.prod(self.grid)
        else:
            return 1

    def write(self) -> str:
        text = f"{self.name.upper()} ({self.specifier})\n"
        if self.specifier == "gamma":
            pass
        elif self.specifier == "automatic":
            line = "{:{f}} {:{f}} {:{f}}  {:{f}} {:{f}} {:{f}}\n".format(
                *self.grid, *self.shift, f="2d"
            )
            text += indent(line.lstrip(" "), "    ")
        else:
            text += f"  {self.nkpoints}\n"
            fmt = ">16.10f"
            for kpt, weight in zip(self.kpoints, self.weights, strict=True):
                line = "{:{f}} {:{f}} {:{f}} {:{f}}\n".format(*kpt, weight, f=fmt)
                text += indent(dedent(line), "    ")

        return text + "\n"

    def change_specifier(
        self,
        new_specifier: KPointsSpecifier,
        lat_vec: npt.NDArray[np.float64],
        alat: float,
    ) -> Self:
        new_specifier = new_specifier.lower()
        match self.specifier:
            case "tpiba":
                kpoints = self.kpoints * (2 * np.pi) / alat
            case "crystal":
                kpoints = np.dot(self.kpoints, _kaxes(lat_vec))

        match new_specifier:
            case "tpiba":
                self.kpoints = kpoints / ((2 * np.pi) / alat)
            case "crystal":
                self.kpoints = np.dot(kpoints, np.linalg.inv(_kaxes(lat_vec)))

        self.specifier = new_specifier


class CellParameters(CardBase):
    name = "cell_parameters"

    valid_specifiers: tuple[CellParametersSpecifier] = ("alat", "bohr", "angstrom")

    axes: npt.NDArray[np.float64]
    specifier: CellParametersSpecifier

    def __init__(
        self,
        axes: npt.ArrayLike[np.floating],
        specifier: CellParametersSpecifier,
    ) -> None:
        self.specifier = specifier.lower()
        self.axes = np.asarray(axes, dtype=float)

    def write(self) -> str:
        text = f"{self.name.upper()} ({self.specifier})\n"
        lines = ""
        for vec in self.axes:
            lines += "{:{f}} {:{f}} {:{f}}\n".format(*vec, f=">16.8f")
        text += indent(dedent(lines), "    ")
        return text + "\n"

    def change_specifier(
        self,
        new_specifier: CellParametersSpecifier,
        alat: float,
    ) -> None:
        s_low = new_specifier.lower()

        vec = self.axes
        match self.specifier:
            case "alat":
                vec *= alat
            case "bohr":
                pass
            case "angstrom":
                vec = ang_to_bohr(vec)

        match s_low:
            case "alat":
                vec /= alat
            case "bohr":
                pass
            case "angstrom":
                vec = bohr_to_ang(vec)

        self.axes = vec
        self.specifier = s_low


class Constraint(ABC):
    constraint_names: ClassVar = frozenset(
        {
            "type_coord",
            "atom_coord",
            "distance",
            "planar_angle",
            "torsional_angle",
            "bennett_proj",
            "potential_wall",
        }
    )

    name: ClassVar[ConstraintName]

    @abstractmethod
    def __init__(self, *args, **kwargs) -> None: ...

    @property
    @abstractmethod
    def values(self) -> list[int | float]: ...


class TypeCoordConstraint(Constraint):
    name = "type_coord"

    atom_type_1: int
    atom_type_2: int
    cutoff_radius: float
    smoothing: float
    constr_target: float | None

    def __init__(
        self,
        atom_type_1: int,
        atom_type_2: int,
        cutoff_radius: float,
        smoothing: float,
        constr_target: float | None = None,
    ) -> None:
        self.atom_type_1 = int(atom_type_1)
        self.atom_type_2 = int(atom_type_2)
        self.cutoff_radius = cutoff_radius
        self.smoothing = smoothing
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, int, float, float]:
        vals = [
            self.atom_type_1,
            self.atom_type_2,
            self.cutoff_radius,
            self.smoothing,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class AtomCoordConstraint(Constraint):
    name = "atom_coord"

    atom_idx: int
    atom_type: int
    cutoff_radius: float
    smoothing: float
    constr_target: float | None

    def __init__(
        self,
        atom_idx: int,
        atom_type: int,
        cutoff_radius: float,
        smoothing: float,
        constr_target: float | None = None,
    ) -> None:
        self.atom_idx = int(atom_idx)
        self.atom_type = int(atom_type)
        self.cutoff_radius = cutoff_radius
        self.smoothing = smoothing
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, int, float, float]:
        vals = [
            self.atom_idx,
            self.atom_type,
            self.cutoff_radius,
            self.smoothing,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class DistanceConstraint(Constraint):
    name = "distance"

    atom_idx_1: int
    atom_idx_2: int
    constr_target: float | None

    def __init__(
        self,
        atom_idx_1: int,
        atom_idx_2: int,
        constr_target: float | None = None,
    ) -> None:
        self.atom_idx_1 = int(atom_idx_1)
        self.atom_idx_2 = int(atom_idx_2)
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, int]:
        vals = [
            self.atom_idx_1,
            self.atom_idx_2,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class PlanarAngleConstraint(Constraint):
    name = "planar_angle"

    atom_idx_1: int
    atom_idx_2: int
    atom_idx_3: int
    constr_target: float | None

    def __init__(
        self,
        atom_idx_1: int,
        atom_idx_2: int,
        atom_idx_3: int,
        constr_target: float | None = None,
    ) -> None:
        self.atom_idx_1 = int(atom_idx_1)
        self.atom_idx_2 = int(atom_idx_2)
        self.atom_idx_3 = int(atom_idx_3)
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, int, int]:
        vals = [
            self.atom_idx_1,
            self.atom_idx_2,
            self.atom_idx_3,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class TorsionalAngleConstraint(Constraint):
    name = "torsional_angle"

    atom_idx_1: int
    atom_idx_2: int
    atom_idx_3: int
    atom_idx_4: int
    constr_target: float | None

    def __init__(
        self,
        atom_idx_1: int,
        atom_idx_2: int,
        atom_idx_3: int,
        atom_idx_4: int,
        constr_target: float | None = None,
    ) -> None:
        self.atom_idx_1 = int(atom_idx_1)
        self.atom_idx_2 = int(atom_idx_2)
        self.atom_idx_3 = int(atom_idx_3)
        self.atom_idx_4 = int(atom_idx_4)
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, int, int, int]:
        vals = [
            self.atom_idx_1,
            self.atom_idx_2,
            self.atom_idx_3,
            self.atom_idx_4,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class BennettProjConstraint(Constraint):
    name = "bennett_proj"

    atom_idx: int
    vector: npt.NDArray[np.float64]
    constr_target: float | None

    def __init__(
        self,
        atom_idx: int,
        vector: npt.ArrayLike[np.floating],
        constr_target: float | None = None,
        *,
        check: bool = True,
    ) -> None:
        vector = np.asarray(vector, dtype=float)
        if (shape := vector.shape) != (3,):
            msg = f"'vector' must have shape (3,) but has shape {shape}!"
            raise ValueError(msg)

        self.atom_idx = int(atom_idx)
        self.vector = vector
        self.constr_target = constr_target

    @property
    def values(self) -> list[int, float, float, float]:
        vals = [
            self.atom_idx,
            *self.vector,
        ]
        if self.constr_target is not None:
            vals.append(self.constr_target)

        return vals


class PotentialWallConstraint(Constraint):
    name = "potential_wall"

    prefactor: float
    exponent: float
    cutoff: float

    def __init__(
        self,
        prefactor: float,
        exponent: float,
        cutoff: float,
    ) -> None:
        self.prefactor = prefactor
        self.exponent = exponent
        self.cutoff = cutoff

    @property
    def values(self) -> list[float, float, float]:
        vals = [
            self.prefactor,
            self.exponent,
            self.cutoff,
        ]

        return vals


class Constraints(CardBase):
    name = "constraints"

    constraint_map = MappingProxyType(
        {
            "type_coord": TypeCoordConstraint,
            "atom_coord": AtomCoordConstraint,
            "distance": DistanceConstraint,
            "planar_angle": PlanarAngleConstraint,
            "torsional_angle": TorsionalAngleConstraint,
            "bennett_proj": BennettProjConstraint,
            "potential_wall": PotentialWallConstraint,
        }
    )

    constraints: list[Constraint]
    tolerance: float | None

    def __init__(
        self,
        constraints: list[Constraint],
        tolerance: float | None = None,
    ):
        if not all(isinstance(i, Constraint) for i in constraints):
            msg = (
                "Received non-constraint type in constraints list!\n"
                "All values must be one of "
                f"{', '.join(i.__name__ for i in Constraints.constraint_map.values())}"
            )
            raise TypeError(msg)

        self.constraints = constraints
        self.tolerance = float(tolerance) if tolerance is not None else tolerance

    @property
    def nconstraints(self) -> int:
        return len(self.constraints)

    def write(self) -> str:
        text = f"{self.name.upper()}\n"
        text += f"  {self.nconstraints}"
        if self.tolerance is not None:
            text += f"  {self.tolerance:e}"
        text += "\n"

        for cons in self.constraints:
            text += f"    {f"'{cons.name}'":17}"
            if isinstance(cons, BennettProjConstraint):
                text += " {:<10d} {:>10.8f} {:>10.8f} {:>10.8f}".format(
                    cons.atom_idx, *cons.vector
                )
                if cons.constr_target is not None:
                    text += f" {cons.constr_target:>10.8f}"
            else:
                for val in cons.values:
                    fmt = "<10d" if isinstance(val, int | np.integer) else ">10.8f"
                    text += f" {val:{fmt}}"
            text += "\n"
        return text + "\n"


class Occupations(CardBase):
    name = "occupations"

    occupations = npt.NDArray[np.float64]
    minority_spin_occs = npt.NDArray[np.float64] | None

    def __init__(
        self,
        occupations: npt.ArrayLike[np.floating],
        minority_spin_occs: npt.ArrayLike[np.floating] | None = None,
    ) -> None:
        self.occupations = np.asarray(occupations, dtype=float)
        if minority_spin_occs is not None:
            if len(minority_spin_occs) != len(self.occupations):
                msg = (
                    "Majority and minority spin occupations must have the same length!\n"
                    f"Majority occupations length: {len(occupations)}\n"
                    f"Minority occupations length: {len(minority_spin_occs)}"
                )
                raise ValueError(msg)

            self.minority_spin_occs = np.asarray(minority_spin_occs, dtype=float)
        else:
            self.minority_spin_occs = minority_spin_occs

    def write(self) -> str:
        text = f"{self.name.upper()}\n"
        for occ_line in batched(self.occupations, n=10):
            text += "   "
            for occ in occ_line:
                text += f" {occ:>.10f}"
            text += "\n"

        if self.minority_spin_occs is not None:
            for occ_line in batched(self.minority_spin_occs, n=10):
                text += "   "
                for occ in occ_line:
                    text += f" {occ:>.10f}"
                text += "\n"

        return text + "\n"


class Solvents(CardBase):
    name = "solvents"
    valid_specifiers: tuple[SolventsSpecifier] = ("1/cell", "mol/l", "g/cm^3")

    specifier: SolventsSpecifier
    labels: list[str]
    densities: list[float] | None
    densities_left: list[float] | None
    densities_right: list[float] | None
    mol_files: list[Path]

    def __init__(
        self,
        specifier: SolventsSpecifier,
        labels: list[str],
        mol_files: list[PathLike],
        densities: list[float] | None = None,
        densities_left: list[float] | None = None,
        densities_right: list[float] | None = None,
    ):
        self.specifier = specifier.lower()

        self.labels = list(labels)
        n_labels = len(self.labels)
        if len(mol_files) != n_labels:
            msg = (
                "Number of MOL files does not equal the number of labels!\n"
                f"# Labels: {n_labels}\n"
                f"# Files:  {len(mol_files)}"
            )
            raise ValueError(msg)
        self.mol_files = [Path(i) for i in mol_files]

        self.densities = None
        self.densities_left = None
        self.densities_right = None
        if densities is not None:
            if not (densities_left is None and densities_right is None):
                msg = "Can not pass `densities_left` and/or `densities_right` if you pass `densities`!"
                raise ValueError(msg)
            elif len(densities) != n_labels:
                msg = (
                    "Number of densities does not equal the number of labels!\n"
                    f"# Labels:    {n_labels}\n"
                    f"# Densities: {len(densities)}"
                )
                raise ValueError(msg)
            self.densities = [float(i) for i in densities]
        elif densities_left is not None and densities_right is not None:
            if len(densities_right) != n_labels or len(densities_left) != n_labels:
                msg = (
                    "Number of left/right densities does not equal the number of labels!\n"
                    f"# Labels:        {n_labels}\n"
                    f"# Densities (L): {len(densities_left)}\n"
                    f"# Densities (R): {len(densities_right)}"
                )
                raise ValueError(msg)
            self.densities_left = [float(i) for i in densities_left]
            self.densities_right = [float(i) for i in densities_right]
        else:
            msg = "Must pass either `densities` or `densities_left` and `densities_right`!"
            raise ValueError(msg)

    def write(self) -> str:
        text = f"{self.name.upper()} ({self.specifier})\n"
        lfmt = max(map(len, self.labels))
        if self.densities is not None:
            for lbl, dens, file in zip(
                self.labels, self.densities, self.mol_files, strict=True
            ):
                text += f"    {lbl:<{lfmt}} {dens:.4f} {file.name}\n"
        else:
            for lbl, ldens, rdens, file in zip(
                self.labels,
                self.densities_left,
                self.densities_right,
                self.mol_files,
                strict=True,
            ):
                text += f"    {lbl:<{lfmt}} {ldens:.4f} {rdens:.4f} {file.name}\n"

        return text + "\n"

    @classmethod
    def from_options(cls, options: dict) -> tuple[Self | None, list[str]]:
        warnings = []
        specifier = options["SOLVENTS_specifier"]
        if specifier == "":
            return None, warnings

        labels = []
        mol_files = []
        densities = []
        densities_right = []
        table = options["SOLVENTS_table"]
        for lbl, dens, dens_r, file in zip(
            table["labels"],
            table["densities"],
            table["densities_right"],
            table["mol_files"],
            strict=True,
        ):
            if lbl == "" or file == "":
                continue
            if " " in lbl:
                warnings.append(f"Can not have whitespace in solvent label {lbl!r}!")
                continue
            elif "!" in lbl:
                warnings.append(f"Can not have '!' character in solvent label {lbl!r}!")
                continue
            labels.append(lbl)
            mol_files.append(file)
            densities.append(dens)
            densities_right.append(dens_r)

        if len(labels) == 0:
            return None, warnings

        if options["RismDefs_laue_both_hands"]:
            return cls(
                specifier=specifier,
                labels=labels,
                mol_files=mol_files,
                densities_left=densities,
                densities_right=densities_right,
            ), warnings
        else:
            return cls(
                specifier=specifier,
                labels=labels,
                mol_files=mol_files,
                densities=densities,
            ), warnings


class HubbardParam(ABC):
    """Base class for representations of a Hubbard parameter in the :class:`Hubbard` card."""

    sorted_param_names: ClassVar = ("U", "J0", "J", "V", "ALPHA")
    sorted_angular_terms: ClassVar = ("s", "p", "d", "f")
    valid_angular_terms: ClassVar = frozenset(sorted_angular_terms)

    hubbard_type: ClassVar[Literal["U", "J0", "J", "V", "ALPHA"]]

    @abstractmethod
    def __init__(self, label: str, manifold: str, **kwargs) -> None: ...

    @staticmethod
    def _join_lbl_mnfld(
        label: str, manifold: str, manifold_2: str | None = None
    ) -> str:
        text = f"{label.title()}-{manifold.lower()}"
        if manifold_2 is not None:
            text += f"-{manifold_2.lower()}"
        return text

    @staticmethod
    def _split_lbl_mnfld(lbl_mnfld: str) -> tuple[str, str, str | None]:
        """Split a string of the form ``lbl-mnfld[-mnfld2]`` into a tuple of the parts.

        For consistency, this will always return three items, even if there is
        only one manifold in the string.

        For example, ``Mn-3d`` returns ``('Mn', '3d', None)``, and
        ``Mn-3p-3s`` into ``('Mn', '3p', '3s')``
        """
        parts = lbl_mnfld.split("-")
        if len(parts) == 2:
            return (parts[0], parts[1], None)
        elif len(parts) == 3:
            return tuple(parts)
        else:
            msg = f"Invalid label-manifold: '{lbl_mnfld}'!"
            raise ValueError(msg)

    @staticmethod
    def _split_mnfld(mnfld: str) -> tuple[str, str | None]:
        parts = mnfld.split("-")
        if len(parts) == 2:
            return parts[0], parts[1]
        else:
            return parts[0], None

    @abstractmethod
    def write(self) -> str: ...

    @classmethod
    @abstractmethod
    def from_str(cls, text: str | list[str]) -> Self: ...


class HubbardU(HubbardParam):
    hubbard_type = "U"

    label: str
    manifold: str
    manifold_2: str | None
    u_val: float
    eigenstates: list[int]

    def __init__(
        self,
        label: str,
        manifold: str,
        u_val: float,
        *,
        manifold_2: str | None = None,
        eigenstates: Iterable[int] | None = None,
    ) -> None:
        self.label = label
        self.manifold = manifold
        self.manifold_2 = manifold_2
        self.u_val = float(u_val)
        self.eigenstates = eigenstates
        if self.eigenstates is not None:
            self.eigenstates = list(map(int, self.eigenstates))

    def write(self) -> str:
        text = "U"
        lbl_mnfld = super()._join_lbl_mnfld(self.label, self.manifold, self.manifold_2)
        text += f"  {lbl_mnfld:>4}  {self.u_val:<6}"
        if self.eigenstates is not None:
            text += " ".join(map(str, self.eigenstates))
        return text.strip()

    @classmethod
    def from_str(cls, text: str) -> Self:
        txt = text.strip()
        if len(txt.splitlines()) > 1:
            msg = "Got more than one line of text for a HubbardU value!"
            raise ValueError(msg)

        tokens = txt.split()
        label, manifold, manifold_2 = cls._split_lbl_mnfld(tokens[1])
        u_val = float(tokens[2])
        eigenstates = [int(i) for i in tokens[3:]] if len(tokens) > 3 else None

        return cls(
            label=label,
            manifold=manifold,
            u_val=u_val,
            manifold_2=manifold_2,
            eigenstates=eigenstates,
        )


class HubbardJ0(HubbardParam):
    # Note that while QE's docs say this can not have 2 manifolds, the
    # `card_hubbard` subroutine in `read_cards.f90` indicates that this is
    # actually allowed.
    hubbard_type = "J0"

    label: str
    manifold: str
    manifold_2: str | None
    j0_val: float

    def __init__(
        self,
        label: str,
        manifold: str,
        j0_val: float,
        *,
        manifold_2: str | None = None,
    ) -> None:
        self.label = label
        self.manifold = manifold
        self.manifold_2 = manifold_2
        self.j0_val = float(j0_val)

    def write(self) -> str:
        text = "J0"
        lbl_mnfld = super()._join_lbl_mnfld(self.label, self.manifold, self.manifold_2)
        text += f" {lbl_mnfld}  {self.j0_val:<6}"
        return text.strip()

    @classmethod
    def from_str(cls, text: str) -> Self:
        txt = text.strip()
        if len(txt.splitlines()) > 1:
            msg = "Got more than one line of text for a HubbardJ0 value!"
            raise ValueError(msg)

        tokens = txt.split()
        label, manifold, manifold_2 = cls._split_lbl_mnfld(tokens[1])
        j0_val = float(tokens[2])
        return cls(
            label=label,
            manifold=manifold,
            j0_val=j0_val,
            manifold_2=manifold_2,
        )


class HubbardAlpha(HubbardParam):
    hubbard_type = "ALPHA"

    label: str
    manifold: str
    alpha_val: float
    eigenstates: list[int]

    def __init__(
        self,
        label: str,
        manifold: str,
        alpha_val: float,
        *,
        eigenstates: Iterable[int] | None = None,
    ) -> None:
        self.label = label
        self.manifold = manifold
        self.alpha_val = float(alpha_val)
        if eigenstates is not None:
            self.eigenstates = list(map(int, eigenstates))
        else:
            self.eigenstates = None

    def write(self) -> str:
        text = "ALPHA"
        lbl_mnfld = super()._join_lbl_mnfld(self.label, self.manifold)
        text += f" {lbl_mnfld}  {self.alpha_val:<6}"
        if self.eigenstates is not None:
            text += " ".join(map(str, self.eigenstates))
        return text.strip()

    @classmethod
    def from_str(cls, text: str) -> Self:
        txt = text.strip()
        if len(txt.splitlines()) > 1:
            msg = "Got more than one line of text for a HubbardAlpha value!"
            raise ValueError(msg)

        tokens = txt.split()
        label, manifold, _ = cls._split_lbl_mnfld(tokens[1])
        alpha_val = float(tokens[2])
        eigenstates = [int(i) for i in tokens[3:]] if len(tokens) > 3 else None

        return cls(
            label=label,
            manifold=manifold,
            alpha_val=alpha_val,
            eigenstates=eigenstates,
        )


class HubbardJ(HubbardParam):
    hubbard_type = "J"

    label: str
    manifold: str
    j_val: float | None = None
    b_val: float | None = None
    e2_val: float | None = None
    e3_val: float | None = None

    def __init__(
        self,
        label: str,
        manifold: str,
        j_val: float | None = None,
        b_val: float | None = None,
        e2_val: float | None = None,
        e3_val: float | None = None,
    ) -> None:
        self.label = label
        self.manifold = manifold

        self.j_val = float(j_val) if j_val is not None else j_val
        self.b_val = float(b_val) if b_val is not None else b_val
        self.e2_val = float(e2_val) if e2_val is not None else e2_val
        self.e3_val = float(e3_val) if e3_val is not None else e3_val

    def write(self) -> str:
        text = ""
        lbl_mnfld = super()._join_lbl_mnfld(self.label, self.manifold)
        if (j_val := self.j_val) is not None:
            text += f"J  {lbl_mnfld:>5}  {j_val:<6}".strip() + "\n"

        if (b_val := self.b_val) is not None:
            text += f"B  {lbl_mnfld:>5}  {b_val:<6}".strip() + "\n"

        if (e2_val := self.e2_val) is not None:
            text += f"E2 {lbl_mnfld:>5}  {e2_val:<6}".strip() + "\n"

        if (e3_val := self.e3_val) is not None:
            text += f"E3 {lbl_mnfld:>5}  {e3_val:<6}".strip() + "\n"

        return text.strip()

    @classmethod
    def from_str(cls, text: str | list[str]) -> Self:
        if isinstance(text, str):
            text = text.strip().splitlines()

        if (nlines := len(text)) > 3:
            msg = f"Hubbard J values can have at most 3 lines, given {nlines}"
            raise ValueError(msg)

        values = {}
        for idx, line in enumerate(text):
            tokens = line.strip().split()
            hubj_part = tokens[0].upper()
            if idx == 0:
                label, manifold, _ = cls._split_lbl_mnfld(tokens[1])
            else:
                tmp_lbl, tmp_mnfld, _ = cls._split_lbl_mnfld(tokens[1])
                if not (
                    tmp_lbl.lower() == label.lower()
                    and tmp_mnfld.lower() == manifold.lower()
                ):
                    msg = (
                        "Multi-line input has inconsistent labels/manifolds!\n"
                        f"Label/manifold #1: {label}-{manifold}\n"
                        f"Label/manifold #{idx}: {tmp_lbl}-{tmp_mnfld}"
                    )
                    raise ValueError(msg)

            values[hubj_part] = float(tokens[2])

        return cls(
            label=label,
            manifold=manifold,
            j_val=values.get("J"),
            b_val=values.get("B"),
            e2_val=values.get("E2"),
            e3_val=values.get("E3"),
        )

    @classmethod
    def join(cls, *hub_js: HubbardJ) -> list[Self]:
        """Join multiple :class:`HubbardJ` instances together."""
        if len(hub_js) == 0:
            return []

        if len(invalid := {i.__name__ for i in hub_js if not isinstance(i, cls)}) > 0:
            msg = f"Received non-{cls.__name__} instance(s) of type(s) {invalid}"
            raise TypeError(msg)

        lbl_mnflds: dict[tuple[str, str], list[HubbardJ]] = {}
        for hj in hub_js:
            lbl_mnfld = (hj.label, hj.manifold)
            if lbl_mnfld not in lbl_mnflds:
                lbl_mnflds[lbl_mnfld] = []
            lbl_mnflds[lbl_mnfld].append(hj)

        joined = []
        for (label, manifold), hjs in lbl_mnflds.items():
            if manifold[1] == "d" and (nhjs := len(hjs)) > 2:
                msg = (
                    f"Found {nhjs} HubbardJ objects for {label}-{manifold}, "
                    "but there can only be at most 2!"
                )
                raise ValueError(msg)
            elif manifold[1] == "f" and (nhjs := len(hjs)) > 3:
                msg = (
                    f"Found {nhjs} HubbardJ objects for {label}-{manifold}, "
                    "but there can only be at most 3!"
                )
                raise ValueError(msg)

            values = {}
            for hj in hjs:
                current = {}
                for k, v in (
                    ("j_val", hj.j_val),
                    ("b_val", hj.b_val),
                    ("e2_val", hj.e2_val),
                    ("e3_val", hj.e3_val),
                ):
                    if v is not None:
                        current[k] = v

                overlap = {
                    k: old_v for k in current if (old_v := values.get(k)) is not None
                }
                if len(overlap) > 0:
                    msg = "Found duplicate definitions of values for HubbardJ parameters!\n"
                    for k, old_v in overlap.items():
                        msg += f"Existing {k}: {old_v} - Duplicate {k}: {current[k]}\n"
                    raise ValueError(msg)

                values.update(current)

            joined.append(cls(label=label, manifold=manifold, **values))

        return joined


class HubbardV(HubbardParam):
    hubbard_type = "V"

    label_1: str
    label_1_manifold: str
    label_1_idx: int
    label_1_manifold_2: str | None
    label_2: str
    label_2_manifold: str
    label_2_idx: int
    label_2_manifold_2: str | None
    v_val: float

    def __init__(
        self,
        label_1: str,
        label_1_manifold: str,
        label_1_idx: int,
        label_2: str,
        label_2_manifold: str,
        label_2_idx: int,
        v_val: float,
        *,
        label_1_manifold_2: str | None = None,
        label_2_manifold_2: str | None = None,
    ) -> None:
        self.label_1 = label_1
        self.label_2 = label_2
        self.label_1_manifold = label_1_manifold
        self.label_2_manifold = label_2_manifold
        self.label_1_manifold_2 = label_1_manifold_2
        self.label_2_manifold_2 = label_2_manifold_2

        self.label_1_idx = int(label_1_idx)
        self.label_2_idx = int(label_2_idx)
        self.v_val = float(v_val)

    def write(self) -> str:
        text = "V  "
        lbl_1_mnfld = super()._join_lbl_mnfld(
            self.label_1, self.label_1_manifold, self.label_1_manifold_2
        )

        lbl_2_mnfld = super()._join_lbl_mnfld(
            self.label_2, self.label_2_manifold, self.label_2_manifold_2
        )

        text += (
            f"{lbl_1_mnfld:<8} "
            f"{lbl_2_mnfld:<8} "
            f"{self.label_1_idx:>2} {self.label_2_idx:>2}    "
            f"{self.v_val:<6}"
        )
        return text.strip()

    @classmethod
    def from_str(cls, text: str) -> Self:
        txt = text.strip()
        if len(txt.splitlines()) > 1:
            msg = "Got more than one line of text for a HubbardV value!"
            raise ValueError(msg)

        tokens = txt.split()
        label_1, label_1_manifold, label_1_manifold_2 = cls._split_lbl_mnfld(tokens[1])
        label_1_idx = int(tokens[3])

        label_2, label_2_manifold, label_2_manifold_2 = cls._split_lbl_mnfld(tokens[2])
        label_2_idx = int(tokens[4])

        v_val = float(tokens[5])

        return cls(
            label_1=label_1,
            label_1_manifold=label_1_manifold,
            label_1_idx=label_1_idx,
            label_2=label_2,
            label_2_manifold=label_2_manifold,
            label_2_idx=label_2_idx,
            v_val=v_val,
            label_1_manifold_2=label_1_manifold_2,
            label_2_manifold_2=label_2_manifold_2,
        )

    def is_onsite(self) -> bool:
        return self.label_1_idx == self.label_2_idx

    def is_intersite(self) -> bool:
        return self.label_1_idx != self.label_2_idx

    @overload
    @staticmethod
    def sort_by_interaction_type(
        v_params: list[HubbardU | HubbardJ0 | HubbardV],
        standard: str | None = None,
        background: str | None = None,
    ) -> list[HubbardU | HubbardJ0 | HubbardV]: ...
    @overload
    @staticmethod
    def sort_by_interaction_type(
        v_params: list[HubbardV],
        standard: str,
        background: str,
    ) -> list[HubbardV]: ...

    @staticmethod
    def sort_by_interaction_type(
        v_params: list[HubbardU | HubbardJ0 | HubbardV],
        standard: str | None = None,
        background: str | None = None,
    ) -> list[HubbardU | HubbardJ0 | HubbardV]:
        """Sort a list of Hubbard V parameters by their interaction type.

        The QE docs state that the 4 types of interaction must be in the
        following order:

        1. Standard-Standard
        2. Standard-Background
        3. Background-Background
        4. Background-Standard

        Parameters
        ----------
        v_params : list of HubbardV or HubbardU
            List of parameters to sort. Can contain **AT MOST** one
            :class:`HubbardU` parameter and **AT MOST** one :class:`HubbardJ0`
            parameter. If there is one :class:`HubbardU` or :class:`HubbardJ0`
            instance, then *both* ``standard`` and ``background`` are optional.
        standard : str, optional
            The full name of the standard label+manifold, e.g. ``Fe-3d``. If
            this is not provided, you must provide either ``background`` or a
            :class:`HubbardU`/:class:`HubbardJ0` instance in ``v_params``.
        background : str, optional
            The full name of the background label+manifold, e.g. ``Fe-3d-4s``.
            If this is not provided, you must provide either ``standard`` or a
            :class:`HubbardU`/:class:`HubbardJ0` instance in ``v_params``.
        """
        if len([i for i in v_params if isinstance(i, HubbardU)]) > 1:
            msg = "Can only pass at most 1 Hubbard U parameter!"
            raise ValueError(msg)
        elif len([i for i in v_params if isinstance(i, HubbardJ0)]) > 1:
            msg = "Can only pass at most 1 Hubbard J0 parameter!"
            raise ValueError(msg)
        elif (
            (standard is None and background is None)
            and not any(isinstance(p, HubbardU | HubbardJ0) for p in v_params)
        ):
            msg = "Can only infer standard AND background when a HubbardU/J0 value is present!"
            raise ValueError(msg)

        if standard is None:
            hub_uj0 = next(i for i in v_params if isinstance(i, HubbardU | HubbardJ0))
            if hub_uj0.manifold_2 is not None:
                msg = "Hubbard U/J0 cannot have more than 1 manifold for a DFT+U+V calculation!"
                raise ValueError(msg)

            standard = HubbardParam._join_lbl_mnfld(hub_uj0.label, hub_uj0.manifold)

        if background is None:
            hvs = iter(i for i in v_params if isinstance(i, HubbardV) and i.is_onsite())
            while background is None:
                hv = next(hvs, None)
                if hv is None:
                    break
                tmp = HubbardParam._join_lbl_mnfld(
                    hv.label_1, hv.label_1_manifold, hv.label_1_manifold_2
                )
                tmp2 = HubbardParam._join_lbl_mnfld(
                    hv.label_2, hv.label_2_manifold, hv.label_2_manifold_2
                )
                if tmp != standard:
                    background = tmp
                elif tmp2 != standard:
                    background = tmp2

            if background is None:
                # Sorting key puts all non-HubbardV in the beginning
                return sorted(v_params, key=lambda x: isinstance(x, HubbardV))

        if standard == background:
            msg = (
                "The standard cannot be the same as the background!\n"
                f"Standard:   '{standard}'\n"
                f"Background: '{background}'"
            )
            raise ValueError(msg)

        # Populate list with defaults
        labeled_params = {i: None for i in range(6)}
        intersite_index = 0
        for param in v_params:
            if isinstance(param, HubbardU):
                labeled_params[0] = param
                continue
            if isinstance(param, HubbardJ0):
                labeled_params[1] = param
                continue

            mnfld_1 = HubbardParam._join_lbl_mnfld(
                param.label_1, param.label_1_manifold, param.label_1_manifold_2
            )
            mnfld_2 = HubbardParam._join_lbl_mnfld(
                param.label_2, param.label_2_manifold, param.label_2_manifold_2
            )

            if param.is_intersite():
                if mnfld_1 == standard:
                    labeled_params[intersite_index + 1001] = param
                    intersite_index += 1
                else:
                    labeled_params[intersite_index + 10001] = param
                    intersite_index += 1
                continue

            if (mnfld_1, mnfld_2) == (standard, standard):
                if labeled_params.get(0) is not None:
                    msg = "Standard-Standard HubbardV found with existing HubbardU!"
                    raise ValueError(msg)

                labeled_params[2] = param
            elif (mnfld_1, mnfld_2) == (standard, background):
                labeled_params[3] = param
            elif (mnfld_1, mnfld_2) == (background, background):
                labeled_params[4] = param
            elif (mnfld_1, mnfld_2) == (background, standard):
                labeled_params[5] = param
            else:
                msg = (
                    "Unknown relationship detected!\n"
                    f"Parameter: {param.write()}"
                )
                raise ValueError(msg)

        sorted_params = [ # Sort by key, extract only non-None values
            i[1] for i in sorted(labeled_params.items(), key=lambda k: k[0])
            if i[1] is not None
        ]
        return sorted_params


def _check_label(label: str, species: set[str]) -> str:
    msg = ""
    if label not in species:
        msg = f"Label {label!r} is not in the CJSON's species!"
    return msg


def _check_manifold[T: str | None](manifold: T) -> tuple[T, str]:
    if manifold is None:
        return manifold, ""

    manifold_l = manifold[1].lower()
    if manifold_l not in HubbardParam.valid_angular_terms:
        msg = (
            f"Invalid manifold '{manifold}', "
            f"angular term must be one of {HubbardParam.sorted_angular_terms}"
        )
        return manifold, msg

    manifold_n = int(manifold[0])
    if (
        (manifold_l == "s" and manifold_n < (req_n := 1))
        or (manifold_l == "p" and manifold_n < (req_n := 2))
        or (manifold_l == "d" and manifold_n < (req_n := 3))
        or (manifold_l == "f" and manifold_n < (req_n := 4))
    ):
        msg = f"Invalid manifold '{manifold}'!\n{manifold_l} orbital must have n >= {req_n}"
        return manifold, msg

    return manifold.lower(), ""


class Hubbard(CardBase):
    name = "hubbard"

    hub_type_map = MappingProxyType(
        {
            "U": HubbardU,
            "ALPHA": HubbardAlpha,
            "J0": HubbardJ0,
            "J": HubbardJ,
            "B": HubbardJ,
            "E2": HubbardJ,
            "E3": HubbardJ,
            "V": HubbardV,
        }
    )

    valid_specifiers: tuple[HubbardSpecifier] = (
        "atomic",
        "ortho-atomic",
        "norm-atomic",
        "wf",
        "pseudo",
    )

    specifier: HubbardSpecifier
    params: list[HubbardParam]

    def __init__(
        self,
        specifier: HubbardSpecifier,
        params: list[HubbardParam],
        *,
        disable_sort_and_group: bool = False,
    ) -> None:
        self.specifier = specifier.lower()

        if not disable_sort_and_group:
            self.params = Hubbard.group_and_sort(params)
        else:
            self.params = params

    @classmethod
    def read(cls, lines: list[str]) -> Self:
        specifier = lines[0].split()[1].strip("{}()").lower()

        dft_u = False
        dft_uj = False
        dft_uv = False

        hub_types = {i.split()[0].upper() for i in lines[1:]}

        if hub_types.issubset({"U", "J0", "ALPHA"}):
            dft_u = True
        elif hub_types.issubset({"U", "J", "B", "E2", "E3"}):
            dft_uj = True
        elif hub_types.issubset({"U", "J0", "V"}):
            dft_uv = True

        if not any((dft_u, dft_uj, dft_uv)):
            msg = (
                "Could not determine the calculation type!\n"
                f"Detected Hubbard parameter types: {hub_types}"
            )
            raise ValueError(msg)

        if dft_u + dft_uj + dft_uv > 1:
            msg = "Detected incompatible sets of Hubbard parameters!"
            raise ValueError(msg)

        params = []
        for idx, line in enumerate(lines[1:]):
            line = line.strip()
            hub_type = line.split()[0].upper()
            try:
                params.append(Hubbard.hub_type_map[hub_type].from_str(line))
            except Exception as exc:
                exc.add_note(f"Error occurred on line {idx} of the HUBBARD card")
                raise

        return cls(specifier=specifier, params=params)

    def write(self) -> str:
        text = f"HUBBARD ({self.specifier})\n"
        for param in self.params:
            text += indent(f"{param.write()}\n", "    ")
        return text + "\n"

    @staticmethod
    def group_and_sort(hubbard_params: list[HubbardParam]) -> list[HubbardParam]:
        """Group and sort a list of Hubbard parameters.

        Notes
        -----
        If they are present, :class:`HubbardJ` parameters are joined using
        :meth:`HubbardJ.join`, which will take ``J`` and ``B`` or ``E2``/``E3``
        values for the same label-manifold into a single instance of the class.

        After this, parameters are grouped by their label-manifold, even between
        different types of Hubbard parameters.

        For regular DFT+U, :class:`HubbardU`, :class:`HubbardJ0`, and
        :class:`HubbardAlpha` parameters are grouped.

        For DFT+U+J, the :class:`HubbardU` and :class:`HubbardJ` parameters for
        the same label-manifold are grouped.

        For DFT+U+V, :class:`HubbardU`, :class:`HubbardJ0`, and
        :class:`HubbardV` parameters for the same label-manifold are grouped.
        The parameters are sorted by :meth:`HubbardV.sort_by_interaction_type`.
        """
        if len(hubbard_params) == 0:
            return []

        j_params = [i for i in hubbard_params if isinstance(i, HubbardJ)]
        for p in j_params:
            hubbard_params.remove(p)

        hubbard_params.extend(HubbardJ.join(*j_params))

        # Track standard (std) and background (bg) manifolds.
        # Enables grouping the bg-bg HubbardV sites.
        std_bg_lbl_mnflds = set()
        bg_std_lbl_mnflds = {}
        lbl_mnfld_params: dict[str, list[HubbardParam]] = {}
        loop_count = 0
        while len(hubbard_params) > 0 and loop_count < 20:
            # This loop removes the first item of the input list, gets its label
            # and manifold (with optional second manifold), and cataloging it in
            # the lbl_mnfld_params dictionary.
            # In the case the parameter is a background-background HubbardV and
            # we don't know what the related standard is, it appends the
            # parameter to the list which guarantees that it will have a known
            # standard by the time it is hit again.
            # In case this logic fails for any reason, the loop count should be
            # incremented and eventually will cause the loop to stop.
            param = hubbard_params.pop(0)
            if isinstance(param, HubbardU | HubbardJ0 | HubbardAlpha | HubbardJ):
                if (
                    isinstance(param, HubbardU | HubbardJ0)
                    and param.manifold_2 is not None
                ):
                    lbl_mnfld = (param.label, param.manifold, param.manifold_2)
                else:
                    lbl_mnfld = (param.label, param.manifold)
                    std_bg_lbl_mnflds.add(lbl_mnfld)

                if lbl_mnfld not in lbl_mnfld_params:
                    lbl_mnfld_params[lbl_mnfld] = []

                lbl_mnfld_params[lbl_mnfld].append(param)
            elif isinstance(param, HubbardV):
                if param.label_1_manifold_2 is not None:
                    lbl_mnfld_1 = (
                        param.label_1,
                        param.label_1_manifold,
                        param.label_1_manifold_2,
                    )
                else:
                    lbl_mnfld_1 = (param.label_1, param.label_1_manifold)

                if param.label_2_manifold_2 is not None:
                    lbl_mnfld_2 = (
                        param.label_2,
                        param.label_2_manifold,
                        param.label_2_manifold_2,
                    )
                else:
                    lbl_mnfld_2 = (param.label_2, param.label_2_manifold)

                if (
                    lbl_mnfld_1 in std_bg_lbl_mnflds
                    and lbl_mnfld_2 not in std_bg_lbl_mnflds
                ):
                    bg_std_lbl_mnflds[lbl_mnfld_2] = lbl_mnfld_1

                if (
                    lbl_mnfld_1 == lbl_mnfld_2
                    and len(lbl_mnfld_1) == 2
                    and not (
                        lbl_mnfld_1 in bg_std_lbl_mnflds
                        or lbl_mnfld_1 in std_bg_lbl_mnflds
                    )
                ):
                    std_bg_lbl_mnflds.add(lbl_mnfld_1)

                if lbl_mnfld_1 in std_bg_lbl_mnflds:
                    standard = lbl_mnfld_1
                elif lbl_mnfld_1 in bg_std_lbl_mnflds:
                    standard = bg_std_lbl_mnflds[lbl_mnfld_1]
                elif lbl_mnfld_2 in std_bg_lbl_mnflds:
                    standard = lbl_mnfld_2
                elif lbl_mnfld_2 in bg_std_lbl_mnflds:
                    standard = bg_std_lbl_mnflds[lbl_mnfld_2]
                else:
                    # This is a bg-bg interaction with an unknown corresponding standard.
                    hubbard_params.append(param)
                    loop_count += 1
                    continue

                if standard not in lbl_mnfld_params:
                    lbl_mnfld_params[standard] = []
                lbl_mnfld_params[standard].append(param)

            loop_count = 0

        if loop_count >= 20 or len(hubbard_params) > 0:
            import pprint

            msg = (
                "Logic for sorting/grouping Hubbard parameters failed!\n"
                "This is a developer error!\n"
                "Current status of grouping:\n"
                f"lbl_mnfld_params = {pprint.pformat(lbl_mnfld_params, indent=4)}\n"
                f"std_bg_lbl_mnflds = {std_bg_lbl_mnflds}\n"
                f"bg_std_lbl_mnflds = {pprint.pformat(bg_std_lbl_mnflds, indent=4)}\n"
                "Remaining parameters:\n"
            )
            for leftover_param in hubbard_params:
                msg += leftover_param.write()
            raise RuntimeError(msg)

        param_order = list(Hubbard.hub_type_map)
        sorted_params = []
        for keys, values in lbl_mnfld_params.items():
            if any(isinstance(i, HubbardV) for i in values):
                std = HubbardParam._join_lbl_mnfld(*keys)
                sorted_values = HubbardV.sort_by_interaction_type(
                    values,
                    standard=std,
                    background=None,
                )
            else:
                sorted_values = sorted(
                    values, key=lambda x: param_order.index(x.hubbard_type)
                )
            sorted_params.extend(sorted_values)

        return sorted_params

    @classmethod
    def from_options(
        cls, options: Mapping, species: set[str]
    ) -> tuple[Self | None, list[str]]:
        warnings = []
        params = []
        specifier = options["HUBBARD_specifier"]
        if (hp_file := options["HUBBARD_hp_file"]) != "":
            hp_file = Path(hp_file).resolve()
            try:
                hp_info = Hubbard.read(hp_file.read_text().splitlines()[1:])
            except ValueError:
                warnings.append(
                    "Could not read Hubbard values from file, error occurred during read:\n"
                    f"{tb.format_exc(limit=-2)}"
                )
            else:
                params.extend(hp_info.params)
                if specifier == "":
                    specifier = hp_info.specifier
                elif hp_info.specifier != specifier:
                    warnings.append(
                        f"Selected specifier ({specifier!r}) is not the same as that "
                        f"in the HP output file ({hp_info.specifier!r})! "
                        "Using manually-selected specifier..."
                    )

        if specifier == "":
            return None, warnings

        u_table = options["HUBBARD_U_table"]
        j_table = options["HUBBARD_J_table"]
        v_table = options["HUBBARD_V_table"]
        j0_table = options["HUBBARD_J0_table"]
        alpha_table = options["HUBBARD_ALPHA_table"]

        # HubbardU
        for lbl, mnfld, val in zip(
            u_table["labels"], u_table["manifolds"], u_table["values"], strict=True
        ):
            if lbl == "" or mnfld == "":
                continue
            if (msg := _check_label(lbl, species)) != "":
                warnings.append(msg)
                continue
            mnfld_1, mnfld_2 = HubbardParam._split_mnfld(mnfld)
            mnfld_1, msg1 = _check_manifold(mnfld_1)
            if msg1:
                warnings.append(msg1)
            mnfld_2, msg2 = _check_manifold(mnfld_2)
            if msg2:
                warnings.append(msg2)
            if not (msg1 == "" and msg2 == ""):
                continue
            params.append(HubbardU(lbl, mnfld_1, val, manifold_2=mnfld_2))

        # HubbardJ0
        for lbl, mnfld, val in zip(
            j0_table["labels"], j0_table["manifolds"], j0_table["values"], strict=True
        ):
            if lbl == "" or mnfld == "":
                continue
            if (msg := _check_label(lbl, species)) != "":
                warnings.append(msg)
                continue
            mnfld_1, mnfld_2 = HubbardParam._split_mnfld(mnfld)
            mnfld_1, msg1 = _check_manifold(mnfld_1)
            if msg1:
                warnings.append(msg1)
            mnfld_2, msg2 = _check_manifold(mnfld_2)
            if msg2:
                warnings.append(msg2)
            if not (msg1 == "" and msg2 == ""):
                continue
            params.append(HubbardJ0(lbl, mnfld_1, val, manifold_2=mnfld_2))

        # HubbardAlpha
        for lbl, mnfld, val in zip(
            alpha_table["labels"],
            alpha_table["manifolds"],
            alpha_table["values"],
            strict=True,
        ):
            if lbl == "" or mnfld == "":
                continue
            if (msg := _check_label(lbl, species)) != "":
                warnings.append(msg)
                continue
            mnfld, msg = _check_manifold(mnfld)
            if msg != "":
                warnings.append(msg)
                continue
            params.append(HubbardAlpha(lbl, mnfld, val))

        # HubbardJ
        for lbl, mnfld, j_val, b_val, e2_val, e3_val in zip(
            j_table["labels"],
            j_table["manifolds"],
            j_table["j_values"],
            j_table["b_values"],
            j_table["e2_values"],
            j_table["e3_values"],
            strict=True,
        ):
            if lbl == "" or mnfld == "":
                continue
            if (msg := _check_label(lbl, species)) != "":
                warnings.append(msg)
                continue
            mnfld, msg = _check_manifold(mnfld)
            if msg != "":
                warnings.append(msg)
                continue
            j_val = j_val if j_val > 0 else None
            b_val = b_val if b_val > 0 else None
            e2_val = e2_val if e2_val > 0 else None
            e3_val = e3_val if e3_val > 0 else None
            if all(i is None for i in {j_val, b_val, e2_val, e3_val}):
                continue

            ang_momentum = mnfld[1]
            if ang_momentum == "d" and not (e2_val is None and e3_val is None):
                warnings.append(
                    "Can not specify E2 or E3 value for d-orbital manifold "
                    f"({HubbardParam._join_lbl_mnfld(lbl, mnfld)})"
                )
                continue
            elif ang_momentum == "f" and b_val is not None:
                warnings.append(
                    "Can not specify B value for f-orbital manifold "
                    f"({HubbardParam._join_lbl_mnfld(lbl, mnfld)})"
                )
                continue
            params.append(HubbardJ(lbl, mnfld, j_val, b_val, e2_val, e3_val))

        # HubbardV
        for lbl1, mnfld1, lbl2, mnfld2, idx1, idx2, val in zip(
            v_table["labels_1"],
            v_table["manifolds_1"],
            v_table["labels_2"],
            v_table["manifolds_2"],
            v_table["indices_1"],
            v_table["indices_2"],
            v_table["values"],
            strict=True,
        ):
            if (
                lbl1 == ""
                or mnfld1 == ""
                or lbl2 == ""
                or mnfld2 == ""
                or idx1 == -1
                or idx2 == -1
            ):
                continue

            if (msg := _check_label(lbl1, species)) != "":
                warnings.append(msg)
                continue
            if (msg := _check_label(lbl2, species)) != "":
                warnings.append(msg)
                continue

            lbl1_mnfld1, lbl1_mnfld2 = HubbardParam._split_mnfld(mnfld1)
            lbl2_mnfld1, lbl2_mnfld2 = HubbardParam._split_mnfld(mnfld2)
            lbl1_mnfld1, msg1 = _check_manifold(lbl1_mnfld1)
            if msg1:
                warnings.append(msg1)
            lbl1_mnfld2, msg2 = _check_manifold(lbl1_mnfld2)
            if msg2:
                warnings.append(msg2)
            lbl2_mnfld1, msg3 = _check_manifold(lbl2_mnfld1)
            if msg3:
                warnings.append(msg3)
            lbl2_mnfld2, msg4 = _check_manifold(lbl2_mnfld2)
            if msg4:
                warnings.append(msg4)
            if not (msg1 == "" and msg2 == "" and msg3 == "" and msg4 == ""):
                continue
            params.append(
                HubbardV(
                    label_1=lbl1,
                    label_1_manifold=lbl1_mnfld1,
                    label_1_manifold_2=lbl1_mnfld2,
                    label_1_idx=idx1,
                    label_2=lbl2,
                    label_2_manifold=lbl2_mnfld1,
                    label_2_manifold_2=lbl2_mnfld2,
                    label_2_idx=idx2,
                    v_val=val,
                )
            )

        if len(params) == 0:
            return None, warnings

        return cls(specifier=specifier, params=params), warnings

    @property
    def species(self) -> set[str]:
        species = set()
        for param in self.params:
            if isinstance(param, HubbardV):
                species.update({param.label_1, param.label_2})
            else:
                species.add(param.label)
        return species
