"""This script writes the entirety of the QE generator's ``options.toml``
file.

This script is structured in two main parts, the Basic tab and the
Block tabs.

The ``BasicTab`` class is composed of instances of the
``BasicOption`` dataclass, and is generally supposed to be where the
most common user options are placed. It also contains some of the
special options such as ``Title``, ``Theory``, ``Basis``, and so on.
If you are adding a new option to the Basic tab, it should go into
that class.

The function ``write_block_tab`` is designed to allow for automatic
writing of the various input sections that QE offers. If you wish to
add a new block or change an existing block, do not just add the
options using the ``custom_opts`` dict, add the block and its
options into the correct Python module located at
``src/avogadro_qe_generator/input_blocks``, and write the
toolTips and labels to the ``option_extras.py`` file, then just put
the relevant block enum, tab name, and block extras into the ``tabs``
dict near the bottom of this file.

Notes
-----
If you are supplying a value that is best expressed in scientific
notation, use the ``override_type`` option in ``BlockOption`` to make
the option a string instead of a floating point number. This is because
the Qt widget that is currently used is a ``QDoubleSpinBox``, which can
not handle scientific notation. This may change in the future, but for
now it this is the simplest workaround.
"""

from types import MappingProxyType
from typing import Literal, TypedDict

from .cards import (
    AtomicPositions,
    CellParameters,
    Hubbard,
    KPoints,
    Solvents,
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
    CellDefs,
    ControlDefs,
    ElectronsDefs,
    FcpDefs,
    IonsDefs,
    NamelistDefType,
    RismDefs,
    SystemDefs,
)

FUNCTIONALS = (
    "vdW-DF-C09",
    "PBE",
    "PBE0",
    "PZ (LDA)",
    "BEEF",
    "BEEF-vdW",
    "BEEF_lxc",
    "bp",
    "PW91",
    "BLYP",
    "revPBE",
    "rPBE",
    "PW86PBE",
    "B86bPBE",
    "PBEsol",
    "PBEQ2D",
    "HCTH/120",
    "OLYP",
    "WC",
    "SOGGA08",
    "optB88",
    "optB86",
    "EV93",
    "TPSS",
    "M06-L",
    "TB09",
    "CTB09",
    "B86bPBE (Hybrid)",
    "BHandHLYP",
    "HSE-06",
    "B3LYP",
    "B3LYP-v1r",
    "X3LYP",
    "VWN-RPA",
    "GauPBE",
    "vdW-DF",
    "vdW-DF2",
    "vdW-DF3-opt1",
    "vdW-DF3-opt2",
    "vdW-DF-c6",
    "vdW-DF3-mc",
    "vdW-DF2-C09",
    "vdW-DF-obk8",
    "vdW-DF-ob86",
    "vdW-DF2-b86r",
    "vdW-DF-cx",
    "vdW-DF-cx0",
    "vdW-DF-cx0p",
    "vdW-DF-ahcx",
    "vdW-DF2-0",
    "vdW-DF2-ah",
    "vdW-DF2-br0",
    "vdW-DF2-ahbr",
    "vdW-DF-c090",
    "rVV10",
    "rVV10-SCAN",
)

FUNCTIONAL_ALIASES = {
    "PZ (LDA)": "PZ",
    "PBEQ2D": "Q2D",
    "HCTH/120": "HCTH",
    "SOGGA08": "SOGGA",
    "optB88": "OPTBK88",
    "optB86": "OPTB86B",
    "M06-L": "M06L",
    "B86bPBE (Hybrid)": "B86BX",
    "BHandHLYP": "BHAHLYP",
    "HSE-06": "HSE",
}


class BasicOption(TypedDict):
    """Possible values for a user option."""

    type: Literal[
        "string",
        "stringList",
        "filePath",
        "boolean",
        "integer",
        "float",
        "text",
        "table",
        "editableTable",
    ]
    default: str | int
    label: str
    values: tuple
    toolTip: str
    hide: bool
    minimum: int | float
    maximum: int | float
    precision: int
    prefix: str
    suffix: str
    hasSentinel: bool
    order: float
    pathType: Literal["file", "directory"]
    # For editableTable only:
    columns: dict[str, dict]
    rows: dict[str, dict]


BASIC_TAB = MappingProxyType(
    {
        "Title": BasicOption(
            type="string",
            default="",
            label="Title",
            toolTip="Title of the input file",
        ),
        "Filename Base": BasicOption(
            type="string",
            default="job",
            label="Filename Base",
        ),
        "Calculation Type": BasicOption(
            type="stringList",
            default=0,
            label="Calculation Type",
            values=(
                "scf",
                "nscf",
                "bands",
                "relax",
                "md",
                "vc-relax",
                "vc-md",
            ),
            toolTip="Type of calculation to run.",
        ),
        "Theory": BasicOption(
            type="stringList",
            default=0,
            label="Theory",
            values=("", *FUNCTIONALS),
        ),
        "Charge": BasicOption(
            type="float",
            default=0,
            label="Charge",
        ),
        "basic_constrain": BasicOption(
            type="boolean",
            default=False,
            label="Use Constraints",
        ),
        "basic_ecutwfc": BasicOption(
            type="integer",
            label="Kinetic Energy Cutoff",
            toolTip="`ecutwfc` in &SYSTEM, given in Rydberg.",
            hasSentinel=True,
            maximum=10_000,
            minimum=1,
            suffix=" Ry",
        ),
        "basic_conv_thr": BasicOption(
            type="float",
            label="SCF Convergence Threshold",
            toolTip="`conv_thr` in &ELECTRONS, given in Rydberg.",
            hasSentinel=True,
            precision=10,
            default=1e-7,
            suffix=" Ry",
        ),
        "basic_pseudo_dir": BasicOption(
            type="filePath",
            label="Pseudopotential Directory",
            toolTip="The directory that your pseudopotentials are in.",
            pathType="directory",
        ),
        "basic_at_pos_specifier": BasicOption(
            type="stringList",
            default="angstrom",
            label="Atomic Positions Specifier",
            values=AtomicPositions.valid_specifiers,
            toolTip=(
                "Change the specifier for the ATOMIC_POSITIONS card.\n"
                "Note that selecting `crystal` puts atomic position in crystal "
                "means the fractional locations are fractions of the cell parameters "
                "matrix in bohr regardless of the CELL_PARAMETERS card's specifier."
            ),
        ),
        "basic_cell_params_specifier": BasicOption(
            type="stringList",
            default="angstrom",
            label="Cell Parameters Units",
            values=CellParameters.valid_specifiers,
            toolTip="Change the specifier for the ATOMIC_POSITIONS card.",
        ),
        "basic_kpts_specifier": BasicOption(
            type="stringList",
            default="gamma",
            label="KPoints Specifier",
            values=KPoints.valid_specifiers,
            toolTip="Change the specifier for the K_POINTS card.",
        ),
        "basic_kpts": BasicOption(
            type="editableTable",
            label="K-points",
            toolTip="The number of grid points in each direction",
            rows={
                "grid": {
                    "label": "Grid Points",
                    "toolTip": "Number of K-points in each direction.",
                    "type": "integer",
                    "minimum": 1,
                    "defaults": [1, 1, 1],
                    "order": 0,
                },
                "shift": {
                    "label": "Shift",
                    "toolTip": "Shift of the k-point mesh. Must be 0 or 1!",
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 1,
                    "defaults": [0, 0, 0],
                    "order": 1,
                },
            },
        ),
        "basic_occupations": BasicOption(
            type="stringList",
            label="Occupations",
            values=("", *SystemDefs.occupations.allowed_values),
            toolTip=(
                "Set the occupations option in the &SYSTEM namelist. "
                "If set to `from_input`, this will try to use the occupations "
                "in the current system to create the card if it is present."
            ),
        ),
    }
)


_NSOLV = 8

CARD_TABS: dict[str, dict[str, BasicOption]] = {
    "SOLVENTS": {
        "SOLVENTS_specifier": BasicOption(
            type="stringList",
            label="Specifier",
            values=("", *Solvents.valid_specifiers),
            default=0,
        ),
        "SOLVENTS_table": BasicOption(
            type="editableTable",
            label="Solvents",
            columns={
                "labels": {
                    "label": "Label",
                    "toolTip": "Label for the solvent molecule",
                    "type": "string",
                    "defaults": [""] * _NSOLV,
                    "order": 0,
                },
                "densities": {
                    "label": "Density",
                    "toolTip": (
                        "Density of the solvent molecule. If `laue_both_hands` is `True`, "
                        "this is the density of the solvent molecule on the left-hand side. "
                        "If the value is negative (default), the density is read from the MOL file."
                    ),
                    "type": "float",
                    "precision": 3,
                    "defaults": [-1] * _NSOLV,
                    "minimum": -1,
                    "order": 1,
                },
                "densities_right": {
                    "label": "Density (Right)",
                    "toolTip": (
                        "Density of the solvent molecule on the right-hand side. "
                        "If `laue_both_hands` is not `True`, this is ignored."
                        "If the value is negative (default), the density is read from the MOL file."
                    ),
                    "type": "float",
                    "precision": 3,
                    "defaults": [-1] * _NSOLV,
                    "minimum": -1,
                    "order": 2,
                },
                "mol_files": {
                    "label": "MOL file",
                    "toolTip": "Paths to the MOL files used in the calculation",
                    "type": "filePath",
                    "defaults": [""] * _NSOLV,
                    "order": 3,
                },
            },
        ),
    },
    "HUBBARD": {
        "HUBBARD_specifier": BasicOption(
            type="stringList",
            label="Specifier",
            values=("", *Hubbard.valid_specifiers),
        ),
        "HUBBARD_hp_file": BasicOption(
            type="filePath",
            label="HP Output",
            toolTip=(
                "Path to the HUBBARD.dat file produced by an hp.x calculation. "
                "If this is provided, it will be prepended to any manually-specified "
                "Hubbard parameters."
            ),
        ),
        "HUBBARD_U_table": BasicOption(
            type="editableTable",
            label="Hubbard U",
            columns={
                "labels": {
                    "label": "Label",
                    "type": "string",
                    "defaults": [""] * 8,
                    "order": 0,
                },
                "manifolds": {
                    "label": "Manifold",
                    "type": "string",
                    "placeholderText": "3d / 3p-3s",
                    "defaults": [""] * 8,
                    "order": 1,
                },
                "values": {
                    "label": "U Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 8,
                    "order": 2,
                },
            },
        ),
        "HUBBARD_J_table": BasicOption(
            type="editableTable",
            label="Hubbard J",
            columns={
                "labels": {
                    "label": "Label",
                    "type": "string",
                    "defaults": [""] * 8,
                    "order": 0,
                },
                "manifolds": {
                    "label": "Manifold",
                    "type": "string",
                    "placeholderText": "3d",
                    "defaults": [""] * 8,
                    "order": 1,
                },
                "j_values": {
                    "label": "J Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 8,
                    "order": 2,
                },
                "b_values": {
                    "label": "B Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 8,
                    "order": 3,
                },
                "e2_values": {
                    "label": "E2 Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 8,
                    "order": 4,
                },
                "e3_values": {
                    "label": "E3 Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 8,
                    "order": 5,
                },
            },
        ),
        "HUBBARD_V_table": BasicOption(
            type="editableTable",
            label="Hubbard V",
            columns={
                "labels_1": {
                    "label": "Label 1",
                    "type": "string",
                    "defaults": [""] * 16,
                    "order": 0,
                },
                "manifolds_1": {
                    "label": "Manifold 1",
                    "type": "string",
                    "placeholderText": "3d / 3p-3s",
                    "defaults": [""] * 16,
                    "order": 1,
                },
                "labels_2": {
                    "label": "Label 2",
                    "type": "string",
                    "defaults": [""] * 16,
                    "order": 2,
                },
                "manifolds_2": {
                    "label": "Manifold 2",
                    "type": "string",
                    "placeholderText": "3d / 3p-3s",
                    "defaults": [""] * 16,
                    "order": 3,
                },
                "indices_1": {
                    "label": "Index 1",
                    "type": "integer",
                    "defaults": [0] * 16,
                    "order": 4,
                },
                "indices_2": {
                    "label": "Index 2",
                    "type": "integer",
                    "defaults": [0] * 16,
                    "order": 5,
                },
                "values": {
                    "label": "V Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 16,
                    "order": 6,
                },
            },
        ),
        "HUBBARD_J0_table": BasicOption(
            type="editableTable",
            label="Hubbard J0",
            columns={
                "labels": {
                    "label": "Label",
                    "type": "string",
                    "defaults": [""] * 4,
                    "order": 0,
                },
                "manifolds": {
                    "label": "Manifold",
                    "type": "string",
                    "placeholderText": "3d / 3p-3s",
                    "defaults": [""] * 4,
                    "order": 1,
                },
                "values": {
                    "label": "J0 Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 4,
                    "order": 2,
                },
            },
        ),
        "HUBBARD_ALPHA_table": BasicOption(
            type="editableTable",
            label="Hubbard ALPHA",
            columns={
                "labels": {
                    "label": "Label",
                    "type": "string",
                    "defaults": [""] * 4,
                    "order": 0,
                },
                "manifolds": {
                    "label": "Manifold",
                    "type": "string",
                    "placeholderText": "3d",
                    "defaults": [""] * 4,
                    "order": 1,
                },
                "values": {
                    "label": "ALPHA Value",
                    "type": "float",
                    "precision": 4,
                    "defaults": [0] * 4,
                    "order": 2,
                },
            },
        ),
    },
}


def write_namelist_tab(
    namelist_enum: NamelistDefType,
    tab_name: str,
    extras: dict[NamelistDefType, NamelistExtras],
) -> dict[str, dict]:
    """Return the dictionary defining a block."""
    tab = {}
    for idx, option in enumerate(namelist_enum):
        if (opt_es := extras.get(option)) is not None:
            opt_extras = opt_es
        else:
            opt_extras = {}

        if opt_extras.get("skip", False):
            continue

        opt_dict = {
            "tab": tab_name,
            "label": opt_extras.get("label", option.input_name),
            "type": opt_extras.get("override_type", option.dtype),
            "hasSentinel": "default" not in opt_extras,
            "order": idx,
        }

        if (toolTip := opt_extras.get("toolTip")) is not None:
            opt_dict["toolTip"] = toolTip

        if (allowed_values := option.allowed_values) is not None:
            if opt_extras.get("add_dummy", False):
                allowed_values = ("", *allowed_values)
            opt_dict["values"] = list(allowed_values)

        if (minimum := opt_extras.get("minimum")) is not None:
            opt_dict["minimum"] = minimum

        if (maximum := opt_extras.get("maximum")) is not None:
            opt_dict["maximum"] = maximum

        tab[f"{namelist_enum.__name__}_{option.input_name}"] = opt_dict

    return tab


TabsDict = TypedDict(
    "TabsDict",
    {
        "name": str,
        "extras": dict[NamelistDefType, NamelistExtras],
    },
)


TABS: dict[NamelistDefType, TabsDict] = {
    ControlDefs: {
        "name": "&CONTROL",
        "extras": control_extras,
    },
    SystemDefs: {
        "name": "&SYSTEM",
        "extras": system_extras,
    },
    ElectronsDefs: {
        "name": "&ELECTRONS",
        "extras": electrons_extras,
    },
    IonsDefs: {
        "name": "&IONS",
        "extras": ions_extras,
    },
    CellDefs: {
        "name": "&CELL",
        "extras": cell_extras,
    },
    FcpDefs: {
        "name": "&FCP",
        "extras": fcp_extras,
    },
    RismDefs: {
        "name": "&RISM",
        "extras": rism_extras,
    },
}


def get_options() -> dict:
    created_tabs = [
        "Basic",
        "&CONTROL",
        "&SYSTEM",
        "&ELECTRONS",
        "&IONS",
        "HUBBARD",
        "&CELL",
        "&FCP",
        "&RISM",
        "SOLVENTS",
    ]
    options = {}
    for idx, (key, val) in enumerate(BASIC_TAB.items()):
        options[key] = {"tab": "Basic", "order": idx, **val}

    for tab, widgets in CARD_TABS.items():
        # created_tabs.append(tab)
        for idx, (name, widget) in enumerate(widgets.items()):
            options[name] = {"tab": tab, "order": idx, **widget}

    for key, val in TABS.items():
        tab_name = val["name"]
        tab_dict = write_namelist_tab(
            namelist_enum=key,
            tab_name=tab_name,
            extras=val["extras"],
        )
        # created_tabs.append(tab_name)

        options.update(tab_dict)
    options.update({"tabs": created_tabs})
    return options
