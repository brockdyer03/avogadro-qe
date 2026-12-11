from typing import NotRequired, TypedDict

from .namelists import (
    CellDefs,
    ControlDefs,
    ElectronsDefs,
    FcpDefs,
    IonsDefs,
    RismDefs,
    SystemDefs,
)

NamelistExtras = TypedDict(
    "NamelistExtras",
    {
        "skip": NotRequired[bool],
        "label": NotRequired[str],
        "add_dummy": NotRequired[bool],
        "override_type": NotRequired[str],
        "toolTip": NotRequired[str],
        "minimum": NotRequired[int | float],
        "maximum": NotRequired[int | float],
    },
)

control_extras: dict[ControlDefs, NamelistExtras] = {
    ControlDefs.calculation: {"skip": True},
    ControlDefs.title: {"skip": True},
    ControlDefs.pseudo_dir: {"skip": True},
    ControlDefs.verbosity: {"add_dummy": True},
    ControlDefs.restart_mode: {"add_dummy": True},
    ControlDefs.disk_io: {"add_dummy": True},
}

system_extras: dict[SystemDefs, NamelistExtras] = {
    SystemDefs.ibrav: {"skip": True},
    SystemDefs.nat: {"skip": True},
    SystemDefs.ntyp: {"skip": True},
    SystemDefs.tot_charge: {"skip": True},
    SystemDefs.occupations: {"skip": True},
    SystemDefs.smearing: {"add_dummy": True},
    SystemDefs.pol_type: {"add_dummy": True},
    SystemDefs.exxdiv_treatment: {"add_dummy": True},
    SystemDefs.exx_type: {"add_dummy": True},
    SystemDefs.constrained_magnetization: {"add_dummy": True},
    SystemDefs.assume_isolated: {"add_dummy": True},
    SystemDefs.esm_bc: {"add_dummy": True},
    SystemDefs.vdw_corr: {"add_dummy": True},
    SystemDefs.celldm: {"skip": True},
    SystemDefs.a: {"skip": True},
    SystemDefs.b: {"skip": True},
    SystemDefs.c: {"skip": True},
    SystemDefs.cosab: {"skip": True},
    SystemDefs.cosac: {"skip": True},
    SystemDefs.cosbc: {"skip": True},
    SystemDefs.space_group: {"skip": True},
    SystemDefs.uniqueb: {"skip": True},
    SystemDefs.rhombohedral: {"skip": True},
    SystemDefs.origin_choice: {"skip": True},
}

electrons_extras: dict[ElectronsDefs, NamelistExtras] = {
    ElectronsDefs.conv_thr: {"skip": True},
    ElectronsDefs.mixing_mode: {"add_dummy": True},
    ElectronsDefs.diagonalization: {"add_dummy": True},
    ElectronsDefs.efield_phase: {"add_dummy": True},
    ElectronsDefs.startingpot: {"add_dummy": True},
    ElectronsDefs.startingwfc: {"add_dummy": True},
}

ions_extras: dict[IonsDefs, NamelistExtras] = {
    IonsDefs.ion_positions: {"add_dummy": True},
    IonsDefs.ion_velocities: {"add_dummy": True},
    IonsDefs.ion_dynamics: {"add_dummy": True},
    IonsDefs.pot_extrapolation: {"add_dummy": True},
    IonsDefs.wfc_extrapolation: {"add_dummy": True},
    IonsDefs.ion_temperature: {"add_dummy": True},
}

cell_extras: dict[CellDefs, NamelistExtras] = {
    CellDefs.cell_dynamics: {"add_dummy": True},
    CellDefs.cell_dofree: {"add_dummy": True},
}

fcp_extras: dict[FcpDefs, NamelistExtras] = {
    FcpDefs.fcp_dynamics: {"add_dummy": True},
    FcpDefs.fcp_temperature: {"add_dummy": True},
}

rism_extras: dict[RismDefs, NamelistExtras] = {
    RismDefs.closure: {"add_dummy": True},
    RismDefs.starting1d: {"add_dummy": True},
    RismDefs.starting3d: {"add_dummy": True},
    RismDefs.laue_wall: {"add_dummy": True},
}
