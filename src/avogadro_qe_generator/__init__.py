import argparse
import json
import sys
from pathlib import Path
from types import MappingProxyType
from typing import overload

import numpy as np
from quadrupole import Element

from .cards import (
    AtomicForces,
    AtomicPositions,
    AtomicSpecies,
    AtomicVelocities,
    CellParameters,
    Constraints,
    DistanceConstraint,
    Hubbard,
    KPoints,
    Occupations,
    PlanarAngleConstraint,
    Solvents,
    TorsionalAngleConstraint,
    ang_to_bohr,
    as_element,
    bohr_to_ang,
    kpoint_mesh,
)
from .namelist_extras import (
    NamelistExtras,
    cell_extras,
    control_extras,
    electrons_extras,
    fcp_extras,
    ions_extras,
    rism_extras,
    system_extras,
)
from .namelists import (
    Cell,
    CellDefs,
    Control,
    ControlDefs,
    Electrons,
    ElectronsDefs,
    Fcp,
    FcpDefs,
    Ions,
    IonsDefs,
    NamelistClass,
    NamelistDef,
    NamelistDefType,
    Rism,
    RismDefs,
    System,
    SystemDefs,
)
from .qe_options import FUNCTIONAL_ALIASES, get_options

MISSING = "<MISSING>"
REPO_LINK = "https://github.com/brockdyer03/avogadro-qe/"

CENTERINGS = {
    "P": "Simple",
    "A": "Base-centered",
    "B": "Base-centered",
    "C": "Base-centered",
    "I": "Body-centered",
    "F": "Face-centered",
}

DEF_CLASS_MAP = MappingProxyType(
    {
        ControlDefs: Control,
        SystemDefs: System,
        ElectronsDefs: Electrons,
        IonsDefs: Ions,
        CellDefs: Cell,
        FcpDefs: Fcp,
        RismDefs: Rism,
    }
)


@overload
def _get_namelist_items[T: ControlDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Control: ...
@overload
def _get_namelist_items[T: SystemDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> System: ...
@overload
def _get_namelist_items[T: ElectronsDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Electrons: ...
@overload
def _get_namelist_items[T: IonsDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Ions: ...
@overload
def _get_namelist_items[T: CellDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Cell: ...
@overload
def _get_namelist_items[T: FcpDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Fcp: ...
@overload
def _get_namelist_items[T: RismDefs](
    namelist: type[T], opts: dict, extras: dict[T, NamelistExtras]
) -> Rism: ...
def _get_namelist_items(
    namelist: NamelistDefType, opts: dict, extras: dict[NamelistDef, NamelistExtras]
) -> NamelistClass:
    nml_items = {}
    for kwd in namelist:
        # Skip skipped keywords. These will be in the basic tab.
        if kwd in extras and extras[kwd].get("skip", False):
            continue

        val = opts.get(kwd.get_json_key())

        if val is None:
            continue

        try:
            val = kwd.datatype(val)
        except ValueError:
            pass

        if kwd.datatype is str and val == "":
            continue

        nml_items[kwd.input_name] = val

    return DEF_CLASS_MAP[namelist](**nml_items)


def generateInputFile(input_json: dict[str, dict]) -> tuple[str, list[str], list[str]]:
    warnings = []
    syntax_groups = ["default"]
    opts = input_json["options"]
    cjson = input_json["cjson"]

    unit_cell = cjson["unitCell"]

    elems = [Element(e) for e in cjson["atoms"]["elements"]["number"]]
    coords = np.array(cjson["atoms"]["coords"]["3d"], dtype=np.float64).reshape(-1, 3)
    lat_vec = np.array(unit_cell["cellVectors"], dtype=np.float64).reshape(-1, 3)
    # alat is always in bohr for QE
    alat = np.linalg.norm(ang_to_bohr(lat_vec[0]))

    frac_coords = np.array(cjson["atoms"]["coords"]["3dFractional"], dtype=np.float64)
    if (frac_coords.round(8) == 1).any():
        warnings.append(
            "Some atoms may be translationally equivalent! Please use "
            "Crystal->Fill Translation Cell to get only periodically inequivalent atoms!"
        )

    title: str = opts["Title"]
    charge: int = opts["Charge"]
    constrain: bool = opts["basic_constrain"]
    at_pos_specifier = opts["basic_at_pos_specifier"]
    use_sg = at_pos_specifier == "crystal_sg"

    run_type = opts["Calculation Type"]
    method = opts["Theory"]

    header = "! File Generated with Avogadro\n"
    # Check for constraints and frozen atoms in cjson
    has_constraints = (
        constrain is True
        and "atoms" in cjson
        and ("constraints" in cjson or "frozen" in cjson)
    )

    if has_constraints and use_sg:
        warnings.append(
            "Can not use space group with constraints, turning off space group, "
            "setting ATOMIC_POSITIONS specifier to 'angstrom'!"
        )
        at_pos_specifier = "angstrom"
        use_sg = False

    control_nml = _get_namelist_items(ControlDefs, opts, control_extras)
    system_nml = _get_namelist_items(SystemDefs, opts, system_extras)
    electrons_nml = _get_namelist_items(ElectronsDefs, opts, electrons_extras)
    cell_nml = _get_namelist_items(CellDefs, opts, cell_extras)
    ions_nml = _get_namelist_items(IonsDefs, opts, ions_extras)
    fcp_nml = _get_namelist_items(FcpDefs, opts, fcp_extras)
    rism_nml = _get_namelist_items(RismDefs, opts, rism_extras)

    control_nml.update("title", title)
    control_nml.update("calculation", run_type)
    control_nml.update("pseudo_dir", opts["basic_pseudo_dir"])

    conv_thr = opts["basic_conv_thr"]
    try:
        conv_thr = float(conv_thr)
    except ValueError:
        conv_thr = 1e-7
    electrons_nml.update("conv_thr", conv_thr)

    ecutwfc = opts["basic_ecutwfc"]
    if ecutwfc is not None:
        system_nml.update("ecutwfc", ecutwfc)
    else:
        system_nml.update("ecutwfc", MISSING)
    system_nml.update("tot_charge", charge)
    if method != "":
        system_nml.update("input_dft", FUNCTIONAL_ALIASES.get(method, method))
    system_nml.update("ibrav", 0)
    if (occs := opts["basic_occupations"]) != "":
        system_nml.update("occupations", occs)

    constraints_card = None
    frozen_atoms = None
    if has_constraints:
        if "constraints" in cjson:
            constraints = []
            for constraint in cjson["constraints"]:
                if len(constraint) == 3:
                    value, atom1, atom2 = constraint
                    constraints.append(
                        DistanceConstraint(int(atom1), int(atom2), value)
                    )
                if len(constraint) == 4:
                    value, atom1, atom2, atom3 = constraint
                    constraints.append(
                        PlanarAngleConstraint(int(atom1), int(atom2), int(atom3), value)
                    )
                if len(constraint) == 5:
                    value, atom1, atom2, atom3, atom4 = constraint
                    constraints.append(
                        TorsionalAngleConstraint(
                            int(atom1), int(atom2), int(atom3), int(atom4), value
                        )
                    )
            constraints_card = Constraints(constraints)

        if "frozen" in cjson["atoms"]:
            frozen = cjson["atoms"]["frozen"]
            atomCount = len(cjson["atoms"]["elements"]["number"])
            if len(frozen) == atomCount:
                frozen_atoms = np.empty((len(cjson["atoms"]), 3), dtype=np.int64)
                # look for 1 or 0
                for i in range(len(frozen)):
                    if frozen[i] == 1:
                        frozen_atoms[i] = np.ones((3,), dtype=np.int64)
                    else:
                        frozen_atoms[i] = np.zeros((3,), dtype=np.int64)
            elif len(frozen) == 3 * atomCount:
                frozen_atoms = np.array(frozen, dtype=np.int64).reshape(-1, 3)
            else:
                msg = "Number of frozen atoms is not possible!"
                raise RuntimeError(msg)

    atoms = []
    if (labels := cjson["atoms"].get("labels")) is not None and not use_sg:
        # Use labels, substituting regular symbols for unlabeled atoms.
        for idx, lbl in enumerate(labels):
            if lbl != "":
                atoms.append(lbl)
            else:
                atoms.append(elems[idx].symbol)
    else:
        atoms.extend(e.symbol for e in elems)

    masses = {e: as_element(e).mass for e in atoms}
    at_spec_card = AtomicSpecies(
        atoms=atoms,
        masses=masses,
        pseudos={e: Path("!PLACEHOLDER!") for e in atoms},
    )
    if use_sg:
        from .spg_utils import get_spacegroup_info

        wyck_pos, warns, lattice_system, extra_info = get_spacegroup_info(
            lat_vec, coords, atoms, hall_number=cjson["unitCell"].get("hallNumber", 0)
        )
        warnings.extend(warns)
        at_pos_card = AtomicPositions(
            specifier=at_pos_specifier,
            atoms=list(wyck_pos.keys()),
            positions=np.fromiter(
                (i["coords"] for i in wyck_pos.values()),
                np.dtype((np.float64, 3)),
            ),
            wyckoff_letters=[i["letter"] for i in wyck_pos.values()],
        )
        system_nml.update("A", unit_cell["a"])
        centering = extra_info["centering"]
        if lattice_system in {"trigonal", "hexagonal"}:
            rhombohedral = extra_info["rhombohedral"]
            system_nml.update("rhombohedral", rhombohedral)
            if rhombohedral:
                system_nml.update("ibrav", 5)
                system_nml.update("cosAB", np.cos(unit_cell["gamma"] * (np.pi / 180)))
            else:
                system_nml.update("ibrav", 4)
                system_nml.update("C", unit_cell["c"])
        elif lattice_system == "monoclinic":
            unique_b = extra_info["unique_b"]
            system_nml.update("unique_b", unique_b)
            system_nml.update("B", unit_cell["b"])
            system_nml.update("C", unit_cell["c"])
            if centering == "P":
                system_nml.update("ibrav", -12 if unique_b else 12)
                system_nml.update("cosAB", np.cos(unit_cell["gamma"] * (np.pi / 180)))
            elif centering in {"A", "B", "C"}:
                system_nml.update("ibrav", -13 if unique_b else 13)
                system_nml.update("cosAC", np.cos(unit_cell["beta"] * (np.pi / 180)))
        elif lattice_system in {"orthorhombic", "tetragonal", "cubic"}:
            system_nml.update("origin_choice", extra_info["origin_choice"])
            if lattice_system == "tetragonal":
                system_nml.update("C", unit_cell["c"])
                system_nml.update("ibrav", 6 if centering == "P" else 7)
            elif lattice_system == "orthorhombic":
                system_nml.update("B", unit_cell["b"])
                system_nml.update("C", unit_cell["c"])
                if centering == "P":
                    system_nml.update("ibrav", 8)
                elif centering in {"B", "C"}:
                    system_nml.update("ibrav", 9)
                elif centering == "A":
                    system_nml.update("ibrav", 91)
                elif centering == "F":
                    system_nml.update("ibrav", 10)
                elif centering == "I":
                    system_nml.update("ibrav", 11)
            elif lattice_system == "cubic":
                if centering == "P":
                    system_nml.update("ibrav", 1)
                elif centering == "F":
                    system_nml.update("ibrav", 2)
                elif centering == "I":
                    system_nml.update("ibrav", 3)
        elif lattice_system == "triclinic":
            system_nml.update("ibrav", 14)
            system_nml.update("A", unit_cell["a"])
            system_nml.update("B", unit_cell["b"])
            system_nml.update("C", unit_cell["c"])
            system_nml.update("cosAB", np.cos(unit_cell["gamma"] * (np.pi / 180)))
            system_nml.update("cosAC", np.cos(unit_cell["beta"] * (np.pi / 180)))
            system_nml.update("cosBC", np.cos(unit_cell["alpha"] * (np.pi / 180)))
        else:
            msg = (
                f"Unrecognized lattice system {lattice_system!r}, this is a developer error!\n"
                f"Please report it at {REPO_LINK}"
            )
            raise ValueError(msg)
        system_nml.update("space_group", extra_info["dataset"].number)

        header += f"! Spacegroup {extra_info['intl']}"
        if lattice_system in {"orthorhombic", "tetragonal", "cubic", "monoclinic"}:
            header += f" - {CENTERINGS[centering]} {lattice_system.title()}\n"
        elif lattice_system in {"trigonal", "hexagonal"}:
            header += " - Rhombohedral" if rhombohedral else " - Hexagonal\n"
        else:
            header += f" - {lattice_system.title()}\n"
    else:
        at_pos_card = AtomicPositions(
            specifier="angstrom",
            atoms=atoms,
            positions=coords,
            force_multipliers=frozen_atoms,
        )
        at_pos_card.change_specifier(at_pos_specifier, lat_vec, alat)

    occupations_card = None
    if system_nml.params.get("occupations") == "from_input":
        if (orbitals := cjson.get("orbitals")) is not None:
            if (occupations := orbitals.get("occupations")) is not None:
                system_nml.update("nspin", 1)
                system_nml.update("nbnd", len(occupations))
                occupations_card = Occupations(occupations)
            elif (
                (alpha_occupations := orbitals.get("alphaOccupations")) is not None
                and (beta_occupations := orbitals.get("betaOccupations")) is not None
            ):
                system_nml.update("nspin", 2)
                system_nml.update("nbnd", len(alpha_occupations))
                occupations_card = Occupations(alpha_occupations, beta_occupations)

        if occupations_card is None:  # Could not construct occupations from cjson
            warnings.append(
                "Occupations card could not be created since no occupations are present in the CJSON!"
            )
            del system_nml.params["occupations"]

    system_nml.update("nat", len(at_pos_card.atoms))
    system_nml.update("ntyp", len(set(at_pos_card.atoms)))

    kpts_specifier = opts["basic_kpts_specifier"]
    if kpts_specifier != "gamma":
        kpts = opts["basic_kpts"]
        kgrid = [
            int(kpts["grid"][0]), int(kpts["grid"][1]), int(kpts["grid"][2])
        ]
        kshift = [
            int(kpts["shift"][0]), int(kpts["shift"][1]), int(kpts["shift"][2])
        ]
        if kpts_specifier == "automatic":
            kpts_card = KPoints(
                specifier=kpts_specifier,
                grid=kgrid,
                shift=kshift,
            )
        elif kpts_specifier == "crystal":
            kpoints = kpoint_mesh(lat_vec, kgrid, kshift)
            kweights = np.ones((len(kpoints),), dtype=np.int64)
            kpts_card = KPoints(
                specifier=kpts_specifier,
                kpoints=kpoints,
                weights=kweights,
            )
    else:
        kpts_card = KPoints(specifier=kpts_specifier)

    if system_nml.params["ibrav"] == 0:
        cell_params_card = CellParameters(
            specifier="angstrom",
            axes=lat_vec,
        )
        cell_params_card.change_specifier(opts["basic_cell_params_specifier"], alat)
    else:
        cell_params_card = None

    hubbard_card, warns = Hubbard.from_options(opts, set(at_spec_card.atoms))
    warnings.extend(warns)
    solvents_card, warns = Solvents.from_options(opts)
    warnings.extend(warns)

    generated_input = header + "\n"
    generated_input += control_nml.write()
    generated_input += system_nml.write()
    generated_input += electrons_nml.write()
    if len(ions_nml.params) > 0:
        generated_input += ions_nml.write()
    if "vc-" in control_nml.params.get("calculation", "scf"):
        generated_input += cell_nml.write()
        syntax_groups.append("cell")
    if control_nml.params.get("lfcp", False):
        generated_input += fcp_nml.write()
        syntax_groups.append("fcp")
    if control_nml.params.get("trism", False):
        generated_input += rism_nml.write()
        syntax_groups.append("rism")

    generated_input += "\n"
    generated_input += at_spec_card.write()
    generated_input += at_pos_card.write()
    generated_input += kpts_card.write()
    if cell_params_card is not None:
        generated_input += cell_params_card.write()
    if constraints_card is not None:
        generated_input += constraints_card.write()
        syntax_groups.append("constraints")
    if hubbard_card is not None:
        generated_input += hubbard_card.write()
    if solvents_card is not None:
        generated_input += solvents_card.write()
    if occupations_card is not None:
        generated_input += occupations_card.write()

    return generated_input, warnings, syntax_groups


def generateInput(input_json: dict, debug: bool) -> dict:  # noqa: FBT001
    if "options" not in input_json or len(input_json["options"]) == 0:
        generated_input = ""
        warnings = ["Can't generate input without options!"]
        syntax_groups = []
        filename = "None.in"
    elif "cjson" not in input_json or "atoms" not in input_json["cjson"]:
        generated_input = ""
        warnings = ["Can't generate input without atoms!"]
        syntax_groups = []
        filename = "None.in"
    else:
        generated_input, warnings, syntax_groups = generateInputFile(input_json)
        filename = input_json["options"]["Filename Base"] + ".in"

    result = {
        "files": [
            {
                "filename": filename,
                "contents": generated_input,
                "highlightStyles": syntax_groups,
            },
        ],
        "mainFile": filename,
    }

    if warnings:
        result["warnings"] = warnings

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--lang", nargs="?", default="en")
    parser.add_argument("--user-options", action="store_true")
    parser.add_argument("--print-options", dest="user_options", action="store_true")
    parser.add_argument("generator", action="store")
    args = parser.parse_args()
    inp = {}
    output = {}
    try:
        if args.user_options:
            output.update({"userOptions": get_options()})
        else:
            inp = json.load(sys.stdin)
            output.update(generateInput(inp, args.debug))

    except Exception as exc:
        exc.add_note(
            "\n\n" + json.dumps(inp, indent=4) + "\n\n" + json.dumps(output, indent=4)
        )
        raise

    if args.debug:
        if "files" not in output:
            output["files"] = []
        output["files"].append(
            {"filename": "debug_info", "contents": json.dumps(inp, indent=4)}
        )

    print(json.dumps(output))
