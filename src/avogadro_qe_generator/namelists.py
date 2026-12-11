"""Module for storing input parameters for Quantum ESPRESSO."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from textwrap import indent
from typing import ClassVar, Literal

__version__ = (7, 6, 0)
"""Version of QE supported"""

type PwscfInputType = str | bool | int | float | Sequence | Mapping


@dataclass(frozen=True)
class NamelistParamDefinition:
    """Base class for all namelist variables."""

    input_name: str
    datatype: type[PwscfInputType]
    required: bool
    shape: tuple | None = None
    allowed_values: tuple[PwscfInputType] | None = None

    @property
    def dtype(self) -> str:
        if self.datatype is str:
            if self.allowed_values is not None:
                return "stringList"
            else:
                return "string"
        elif self.datatype is bool:
            return "boolean"
        elif self.datatype is int:
            return "integer"
        elif self.datatype is float:
            return "float"
        else:
            raise ValueError(
                f"Invalid Type {self.datatype} for {type(self).__name__} member {self}.\n"
                "How did you even get here?"
            )


class NamelistEnumBase(NamelistParamDefinition, Enum):
    """Base class for the namelist enumerations."""

    def __new__(
        cls,
        input_name: str,
        datatype: type[PwscfInputType],
        required: bool,  # noqa: FBT001
        shape: tuple | None = None,
        allowed_values: tuple[PwscfInputType] | None = None,
    ):
        definition = NamelistParamDefinition.__new__(cls)
        definition._value_ = NamelistParamDefinition(
            input_name,
            datatype,
            required,
            shape,
            allowed_values,
        )
        return definition

    @classmethod
    def _missing_(cls, value):
        """Strip leading/trailing whitespace, and make lowercase."""
        val = value.strip().lower()
        if val == "lambda":
            val = "lambda_"

        if val in cls.__members__:
            return cls.__members__[val]
        else:
            msg = f"Input parameter is not in the enum {cls.__name__}"
            raise ValueError(msg)

    def get_json_key(self) -> str:
        """Give the JSON key we will use."""
        return f"{type(self).__name__}_{self.input_name}"


# fmt: off
class ControlDefs(NamelistEnumBase):
    """All variables belonging to the &CONTROL input namelist for ``pw.x``."""

    calculation   = 'calculation',   str,   False, None, ('scf', 'nscf', 'bands', 'relax', 'md', 'vc-relax', 'vc-md')
    title         = 'title',         str,   False
    verbosity     = 'verbosity',     str,   False, None, ('high', 'low')
    restart_mode  = 'restart_mode',  str,   False, None, ('from_scratch', 'restart')
    nstep         = 'nstep',         int,   False
    iprint        = 'iprint',        int,   False
    tstress       = 'tstress',       bool,  False
    tprnfor       = 'tprnfor',       bool,  False
    dt            = 'dt',            float, False
    outdir        = 'outdir',        str,   False
    wfcdir        = 'wfcdir',        str,   False
    prefix        = 'prefix',        str,   False
    max_seconds   = 'max_seconds',   float, False
    etot_conv_thr = 'etot_conv_thr', float, False
    forc_conv_thr = 'forc_conv_thr', float, False
    disk_io       = 'disk_io',       str,   False, None, ('default', 'high', 'medium', 'low', 'nowf', 'minimal', 'none')
    pseudo_dir    = 'pseudo_dir',    str,   False
    tefield       = 'tefield',       bool,  False
    dipfield      = 'dipfield',      bool,  False
    lelfield      = 'lelfield',      bool,  False
    nberrycyc     = 'nberrycyc',     int,   False
    lorbm         = 'lorbm',         bool,  False
    lberry        = 'lberry',        bool,  False
    gdir          = 'gdir',          int,   False
    nppstr        = 'nppstr',        int,   False
    gate          = 'gate',          bool,  False
    twochem       = 'twochem',       bool,  False
    lfcp          = 'lfcp',          bool,  False
    trism         = 'trism',         bool,  False


class SystemDefs(NamelistEnumBase):
    """All variables belonging to the &SYSTEM input namelist for ``pw.x``."""

    ibrav                     = 'ibrav',                     int,   True
    nat                       = 'nat',                       int,   True
    ntyp                      = 'ntyp',                      int,   True
    nbnd                      = 'nbnd',                      int,   False
    nbnd_cond                 = 'nbnd_cond',                 int,   False
    tot_charge                = 'tot_charge',                float, False
    tot_magnetization         = 'tot_magnetization',         float, False
    ecutwfc                   = 'ecutwfc',                   float, True
    ecutrho                   = 'ecutrho',                   float, False
    ecutfock                  = 'ecutfock',                  float, False
    nosym                     = 'nosym',                     bool,  False
    nosym_evc                 = 'nosym_evc',                 bool,  False
    noinv                     = 'noinv',                     bool,  False
    no_t_rev                  = 'no_t_rev',                  bool,  False
    force_symmorphic          = 'force_symmorphic',          bool,  False
    use_all_frac              = 'use_all_frac',              bool,  False
    occupations               = 'occupations',               str,   False, None, ('smearing', 'tetrahedra', 'tetrahedra_lin', 'tetrahedra_opt', 'fixed', 'from_input')
    one_atom_occupations      = 'one_atom_occupations',      bool,  False
    starting_spin_angle       = 'starting_spin_angle',       bool,  False
    degauss_cond              = 'degauss_cond',              float, False
    nelec_cond                = 'nelec_cond',                float, False
    degauss                   = 'degauss',                   float, False
    smearing                  = 'smearing',                  str,   False, None, ('gaussian', 'methfessel-paxton', 'marzari-vanderbilt', 'fermi-dirac')
    nspin                     = 'nspin',                     int,   False
    sic_gamma                 = 'sic_gamma',                 float, False
    pol_type                  = 'pol_type',                  str,   False, None, ('none', 'e', 'h')
    sic_energy                = 'sic_energy',                bool,  False
    sci_vb                    = 'sci_vb',                    float, False
    sci_cb                    = 'sci_cb',                    float, False
    noncolin                  = 'noncolin',                  bool,  False
    ecfixed                   = 'ecfixed',                   float, False
    qcutz                     = 'qcutz',                     float, False
    q2sigma                   = 'q2sigma',                   float, False
    input_dft                 = 'input_dft',                 str,   False
    ace                       = 'ace',                       bool,  False
    exx_fraction              = 'exx_fraction',              float, False
    screening_parameter       = 'screening_parameter',       float, False
    exxdiv_treatment          = 'exxdiv_treatment',          str,   False, None, ('gygi-baldereschi', 'vcut_spherical', 'vcut_ws', 'none')
    exx_type                  = 'exx_type',                  str,   False, None, ('bands', 'band_pairs')
    x_gamma_extrapolation     = 'x_gamma_extrapolation',     bool,  False
    ecutvcut                  = 'ecutvcut',                  float, False
    localization_thr          = 'localization_thr',          float, False
    dmft                      = 'dmft',                      bool,  False
    dmft_prefix               = 'dmft_prefix',               str,   False
    ensemble_energies         = 'ensemble_energies',         bool,  False
    edir                      = 'edir',                      int,   False
    emaxpos                   = 'emaxpos',                   float, False
    eopreg                    = 'eopreg',                    float, False
    eamp                      = 'eamp',                      float, False
    lforcet                   = 'lforcet',                   bool,  False
    constrained_magnetization = 'constrained_magnetization', str,   False, None, ('none', 'total', 'atomic', 'total direction', 'atomic direction')
    lambda_                   = 'lambda',                    float, False
    report                    = 'report',                    int,   False
    lspinorb                  = 'lspinorb',                  bool,  False
    assume_isolated           = 'assume_isolated',           str,   False, None, ('none', 'makov-payne', 'martyna-tuckerman', 'esm', '2D')
    esm_bc                    = 'esm_bc',                    str,   False, None, ('pbc', 'bc1', 'bc2', 'bc3')
    esm_w                     = 'esm_w',                     float, False
    esm_efield                = 'esm_efield',                float, False
    esm_nfit                  = 'esm_nfit',                  int,   False
    lgcscf                    = 'lgcscf',                    bool,  False
    gcscf_mu                  = 'gcscf_mu',                  float, False
    gcscf_conv_thr            = 'gcscf_conv_thr',            float, False
    gcscf_beta                = 'gcscf_beta',                float, False
    vdw_corr                  = 'vdw_corr',                  str,   False, None, ('none', 'grimme-d2', 'grimme-d3', 'tkatchenko-scheffler', 'many-body-dispersion', 'XDM')
    london_s6                 = 'london_s6',                 float, False
    london_rcut               = 'london_rcut',               float, False
    dftd3_version             = 'dftd3_version',             int,   False
    dftd3_threebody           = 'dftd3_threebody',           bool,  False
    ts_vdw_econv_thr          = 'ts_vdw_econv_thr',          float, False
    ts_vdw_isolated           = 'ts_vdw_isolated',           bool,  False
    xdm                       = 'xdm',                       bool,  False
    xdm_a1                    = 'xdm_a1',                    float, False
    xdm_a2                    = 'xdm_a2',                    float, False
    space_group               = 'space_group',               int,   False
    uniqueb                   = 'uniqueb',                   bool,  False
    origin_choice             = 'origin_choice',             int,   False
    rhombohedral              = 'rhombohedral',              bool,  False
    nextffield                = 'nextffield',                int,   False
    celldm                    = 'celldm',                    float, False, (1, 6)
    a                         = 'A',                         float, False
    b                         = 'B',                         float, False
    c                         = 'C',                         float, False
    cosab                     = 'cosAB',                     float, False
    cosac                     = 'cosAC',                     float, False
    cosbc                     = 'cosBC',                     float, False
    zgate                     = 'zgate',                     float, False
    relaxz                    = 'relaxz',                    bool,  False
    block                     = 'block',                     bool,  False
    block_1                   = 'block_1',                   float, False
    block_2                   = 'block_2',                   float, False
    block_height              = 'block_height',              float, False
    starting_charge           = 'starting_charge',           float, False, (1, 'ntyp')
    starting_magnetization    = 'starting_magnetization',    float, False, (1, 'ntyp')
    hubbard_beta              = 'Hubbard_beta',              float, False, (1, 'ntyp')
    angle1                    = 'angle1',                    float, False, (1, 'ntyp')
    angle2                    = 'angle2',                    float, False, (1, 'ntyp')
    fixed_magnetization       = 'fixed_magnetization',       float, False, (1, 3)
    london_c6                 = 'london_c6',                 float, False, (1, 'ntyp')
    london_rvdw               = 'london_rvdw',               float, False, (1, 'ntyp')
    nr1                       = 'nr1',                       int,   False
    nr2                       = 'nr2',                       int,   False
    nr3                       = 'nr3',                       int,   False
    nr1s                      = 'nr1s',                      int,   False
    nr2s                      = 'nr2s',                      int,   False
    nr3s                      = 'nr3s',                      int,   False
    nqx1                      = 'nqx1',                      int,   False
    nqx2                      = 'nqx2',                      int,   False
    nqx3                      = 'nqx3',                      int,   False
    hubbard_occ               = 'Hubbard_occ',               float, False, ((1, 1), ('ntyp', 3))
    starting_ns_eigenvalue    = 'starting_ns_eigenvalue',    float, False, ((1, 1, 1), ('2*lmax+1', 'nspin or npol', 'ntyp'))


class ElectronsDefs(NamelistEnumBase):
    """All variables belonging to the &ELECTRONS input namelist for ``pw.x``."""

    electron_maxstep  = 'electron_maxstep',  int,   False
    exx_maxstep       = 'exx_maxstep',       int,   False
    scf_must_converge = 'scf_must_converge', bool,  False
    conv_thr          = 'conv_thr',          float, False
    adaptive_thr      = 'adaptive_thr',      bool,  False
    conv_thr_init     = 'conv_thr_init',     float, False
    conv_thr_multi    = 'conv_thr_multi',    float, False
    mixing_mode       = 'mixing_mode',       str,   False, None, ('plain', 'TF', 'local-TF')
    mixing_beta       = 'mixing_beta',       float, False
    mixing_ndim       = 'mixing_ndim',       int,   False
    mixing_fixed_ns   = 'mixing_fixed_ns',   int,   False
    diagonalization   = 'diagonalization',   str,   False, None, ('david', 'cg', 'ppcg', 'paro', 'rmm-davidson', 'rmm-paro', 'direct')
    diago_thr_init    = 'diago_thr_init',    float, False
    diago_cg_maxiter  = 'diago_cg_maxiter',  int,   False
    diago_david_ndim  = 'diago_david_ndim',  int,   False
    diago_rmm_ndim    = 'diago_rmm_ndim',    int,   False
    diago_rmm_conv    = 'diago_rmm_conv',    bool,  False
    diago_gs_nblock   = 'diago_gs_nblock',   int,   False
    diago_full_acc    = 'diago_full_acc',    bool,  False
    efield            = 'efield',            float, False
    efield_phase      = 'efield_phase',      str,   False, None, ('read', 'write', 'none')
    startingpot       = 'startingpot',       str,   False, None, ('atomic', 'file')
    startingwfc       = 'startingwfc',       str,   False, None, ('atomic', 'atomic+random', 'random', 'file')
    tqr               = 'tqr',               bool,  False
    real_space        = 'real_space',        bool,  False
    efield_cart       = 'efield_cart',       float, False, (1, 3)


class IonsDefs(NamelistEnumBase):
    """All variables belonging to the &IONS input namelist for ``pw.x``."""

    ion_positions     = 'ion_positions',     str,   False, None, ('default', 'from_input')
    ion_velocities    = 'ion_velocities',    str,   False, None, ('default', 'from_input')
    ion_dynamics      = 'ion_dynamics',      str,   False, None, ('none', 'bfgs', 'damp', 'fire', 'verlet', 'velocity-verlet', 'langevin', 'langevin-smc', 'bfgs', 'damp', 'beeman')
    pot_extrapolation = 'pot_extrapolation', str,   False, None, ('none', 'atomic', 'first_order', 'second_order')
    wfc_extrapolation = 'wfc_extrapolation', str,   False, None, ('none', 'first_order', 'second_order')
    remove_rigid_rot  = 'remove_rigid_rot',  bool,  False
    ion_temperature   = 'ion_temperature',   str,   False, None, ('rescaling', 'rescale-v', 'rescale-T', 'reduce-T', 'nose', 'berendsen', 'andersen', 'svr', 'initial', 'not_controlled')
    tempw             = 'tempw',             float, False
    fnosep            = 'fnosep',            float, False
    nhpcl             = 'nhpcl',             int,   False
    nhptyp            = 'nhptyp',            int,   False
    ndega             = 'ndega',             int,   False
    tolp              = 'tolp',              float, False
    delta_t           = 'delta_t',           float, False
    nraise            = 'nraise',            int,   False
    refold_pos        = 'refold_pos',        bool,  False
    nhgrp             = 'nhgrp',             int,   False, (1, 'ntyp')
    fnhscl            = 'fnhscl',            float, False, (1, 'ntyp')
    upscale           = 'upscale',           float, False
    bfgs_ndim         = 'bfgs_ndim',         int,   False
    tgdiis_step       = 'tgdiis_step',       bool,  False
    trust_radius_max  = 'trust_radius_max',  float, False
    trust_radius_min  = 'trust_radius_min',  float, False
    trust_radius_ini  = 'trust_radius_ini',  float, False
    w_1               = 'w_1',               float, False
    w_2               = 'w_2',               float, False
    fire_alpha_init   = 'fire_alpha_init',   float, False
    fire_falpha       = 'fire_falpha',       float, False
    fire_nmin         = 'fire_nmin',         int,   False
    fire_f_inc        = 'fire_f_inc',        float, False
    fire_f_dec        = 'fire_f_dec',        float, False
    fire_dtmax        = 'fire_dtmax',        float, False


class CellDefs(NamelistEnumBase):
    """All variables belonging to the &CELL input namelist for ``pw.x``."""

    cell_dynamics  = 'cell_dynamics',  str,   False, None, ('none', 'sd', 'damp-pr', 'damp-w', 'bfgs', 'none', 'pr', 'w')
    press          = 'press',          float, False
    wmass          = 'wmass',          float, False
    cell_factor    = 'cell_factor',    float, False
    press_conv_thr = 'press_conv_thr', float, False
    cell_dofree    = 'cell_dofree',    str,   False, None, ('all', 'ibrav', 'a', 'b', 'c', 'fixa', 'fixb', 'fixc', 'x', 'y', 'z', 'xy', 'xz', 'yz', 'xyz', 'shape', 'volume', '2Dxy', '2Dshape', 'epitaxial_ab', 'epitaxial_ac', 'epitaxial_bc')


class FcpDefs(NamelistEnumBase):
    """All variables belonging to the &FCP input namelist for ``pw.x``."""

    fcp_mu           = 'fcp_mu',           float, True
    fcp_dynamics     = 'fcp_dynamics',     str,   False, None, ('none', 'bfgs', 'newton', 'damp', 'lm', 'velocity-verlet', 'verlet')
    fcp_conv_thr     = 'fcp_conv_thr',     float, False
    fcp_ndiis        = 'fcp_ndiis',        int,   False
    freeze_all_atoms = 'freeze_all_atoms', bool,  False
    fcp_mass         = 'fcp_mass',         float, False
    fcp_velocity     = 'fcp_velocity',     float, False
    fcp_temperature  = 'fcp_temperature',  str,   False, None, ('rescaling', 'rescale-v', 'rescale-T', 'reduce-T', 'berendsen', 'andersen', 'initial', 'not_controlled')
    fcp_tempw        = 'fcp_tempw',        float, False
    fcp_tolp         = 'fcp_tolp',         float, False
    fcp_delta_t      = 'fcp_delta_t',      float, False
    fcp_nraise       = 'fcp_nraise',       int,   False


class RismDefs(NamelistEnumBase):
    """All variables belonging to the &RISM input namelist for ``pw.x``."""

    nsolv                 = 'nsolv',                 int,   True
    closure               = 'closure',               str,   False, None, ('kh', 'hnc')
    tempv                 = 'tempv',                 float, False
    ecutsolv              = 'ecutsolv',              float, False
    starting1d            = 'starting1d',            str,   False, None, ('zero', 'file', 'fix')
    starting3d            = 'starting3d',            str,   False, None, ('zero', 'file')
    smear1d               = 'smear1d',               float, False
    smear3d               = 'smear3d',               float, False
    rism1d_maxstep        = 'rism1d_maxstep',        int,   False
    rism3d_maxstep        = 'rism3d_maxstep',        int,   False
    rism1d_conv_thr       = 'rism1d_conv_thr',       float, False
    rism3d_conv_thr       = 'rism3d_conv_thr',       float, False
    mdiis1d_size          = 'mdiis1d_size',          int,   False
    mdiis3d_size          = 'mdiis3d_size',          int,   False
    mdiis1d_step          = 'mdiis1d_step',          float, False
    mdiis3d_step          = 'mdiis3d_step',          float, False
    rism1d_bond_width     = 'rism1d_bond_width',     float, False
    rism1d_dielectric     = 'rism1d_dielectric',     float, False
    rism1d_molesize       = 'rism1d_molesize',       float, False
    rism1d_nproc          = 'rism1d_nproc',          int,   False
    rism3d_conv_level     = 'rism3d_conv_level',     float, False
    rism3d_planar_average = 'rism3d_planar_average', bool,  False
    laue_nfit             = 'laue_nfit',             int,   False
    laue_expand_right     = 'laue_expand_right',     float, False
    laue_expand_left      = 'laue_expand_left',      float, False
    laue_starting_right   = 'laue_starting_right',   float, False
    laue_starting_left    = 'laue_starting_left',    float, False
    laue_buffer_right     = 'laue_buffer_right',     float, False
    laue_buffer_left      = 'laue_buffer_left',      float, False
    laue_both_hands       = 'laue_both_hands',       bool,  False
    laue_wall             = 'laue_wall',             str,   False, None, ('none', 'auto', 'manual')
    laue_wall_z           = 'laue_wall_z',           float, False
    laue_wall_rho         = 'laue_wall_rho',         float, False
    laue_wall_epsilon     = 'laue_wall_epsilon',     float, False
    laue_wall_sigma       = 'laue_wall_sigma',       float, False
    laue_wall_lj6         = 'laue_wall_lj6',         bool,  False
    solute_lj             = 'solute_lj',             str,   False, (1, 'ntyp')
    solute_epsilon        = 'solute_epsilon',        float, False, (1, 'ntyp')
    solute_sigma          = 'solute_sigma',          float, False, (1, 'ntyp')
# fmt: on


type NamelistDefType = type[
    CellDefs | ControlDefs | ElectronsDefs | FcpDefs | IonsDefs | RismDefs | SystemDefs
]

type NamelistDef = (
    CellDefs | ControlDefs | ElectronsDefs | FcpDefs | IonsDefs | RismDefs | SystemDefs
)


def _get_namelist_names(deftype: NamelistDefType) -> tuple[str, ...]:
    return tuple(i.input_name for i in deftype)


class NamelistBase:
    """Base class for instances of namelists."""

    name: ClassVar[
        Literal["cell", "control", "electrons", "fcp", "ions", "rism", "system"]
    ]
    namelist_def: ClassVar[NamelistDefType]
    required: ClassVar[bool]
    params: dict[str, PwscfInputType]
    array_params: ClassVar[tuple[str]]
    namelist_names: tuple[str]

    def __init__(
        self,
        **params: PwscfInputType,
    ):
        self.params = params

    def update(self, key: str, value: PwscfInputType) -> None:
        if key not in self.namelist_names:
            msg = f"Can not add key {key} to namelist {self.name.upper()}!"
            raise ValueError(msg)
        self.params.update({key: value})

    def write(self) -> str:
        lines = []
        try:
            params = {
                k: v
                for k, v in sorted(
                    self.params.items(), key=lambda x: self.namelist_names.index(x[0])
                )
            }
        except Exception as e:
            e.add_note(str(set(self.params) - set(self.namelist_names)))
            raise
        for key, value in params.items():
            key = self.namelist_def(key).input_name
            if isinstance(value, Mapping):
                for idx, val in value.items():
                    if isinstance(val, str):
                        val = f'"{val}",'
                    else:
                        val = f"{val},"

                    if isinstance(idx, tuple):
                        idx = ",".join(map(str, idx))
                    else:
                        idx = str(idx)
                    k = f"{f'{key}({idx})'}"

                    lines.append((k, val))
                continue
            elif isinstance(value, str) and value != "<MISSING>":
                value = f'"{value}",'
            elif isinstance(value, bool):
                value = ".TRUE.," if value else ".FALSE.,"
            elif isinstance(value, float):
                value = f"{round(value, 8)},"
            else:
                value = f"{value},"

            lines.append((key, value))

        text = f"&{self.name.upper()}\n"
        if len(lines) != 0:
            pad = max(len(i[0]) for i in lines)
            text += indent("".join(f"{i[0]:<{pad}} = {i[1]}\n" for i in lines), "    ")
        text += "/\n"
        return text


class Control(NamelistBase):
    """Real instance of the ``&CONTROL`` namelist."""

    name = "control"
    namelist_def = ControlDefs
    required = True
    namelist_names = _get_namelist_names(namelist_def)


class System(NamelistBase):
    """Real instance of the ``&SYSTEM`` namelist."""

    name = "system"
    namelist_def = SystemDefs
    required = True
    namelist_names = _get_namelist_names(namelist_def)


class Electrons(NamelistBase):
    """Real instance of the ``&ELECTRONS`` namelist."""

    name = "electrons"
    namelist_def = ElectronsDefs
    required = True
    namelist_names = _get_namelist_names(namelist_def)


class Ions(NamelistBase):
    """Real instance of the ``&IONS`` namelist."""

    name = "ions"
    namelist_def = IonsDefs
    required = False
    namelist_names = _get_namelist_names(namelist_def)


class Cell(NamelistBase):
    """Real instance of the ``&CELL`` namelist."""

    name = "cell"
    namelist_def = CellDefs
    required = False
    namelist_names = _get_namelist_names(namelist_def)


class Fcp(NamelistBase):
    """Real instance of the ``&FCP`` namelist."""

    name = "fcp"
    namelist_def = FcpDefs
    required = False
    namelist_names = _get_namelist_names(namelist_def)


class Rism(NamelistBase):
    """Real instance of the ``&RISM`` namelist."""

    name = "rism"
    namelist_def = RismDefs
    required = False
    namelist_names = _get_namelist_names(namelist_def)


type NamelistClass = Control | System | Electrons | Ions | Cell | Fcp | Rism
