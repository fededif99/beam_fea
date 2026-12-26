"""
units.py
========
Lightweight, zero-overhead unit system presets and conversion utilities.

The FEA core solves purely in floating-point NumPy/SciPy arrays; all equations
are dimensionally agnostic as long as inputs form a dynamically consistent set
(1 Force = 1 Mass * 1 Length / s²).

Built-in presets:
- ``'si_mm'`` (default): mm, N, MPa, tonne, tonne/mm³, g = 9806.65 mm/s²
- ``'si_m'``:            m, N, Pa, kg, kg/m³, g = 9.80665 m/s²
- ``'imperial_in_lbf'``: in, lbf, psi, slinch, lbf·s²/in⁴, g = 386.0886 in/s²
- ``'imperial_in_kip'``: in, kip, ksi, kip·s²/in, kip·s²/in⁴, g = 386.0886 in/s²
- ``'imperial_ft_lbf'``: ft, lbf, psf, slug, slug/ft³, g = 32.17405 ft/s²
"""

from dataclasses import dataclass
from typing import Union
import numpy as np


# Exact physical constants (ISO 80000 / NIST)
_MM_PER_IN = 25.4
_MM_PER_FT = 304.8
_LBM_IN_KG = 0.45359237
_G_M_S2 = 9.80665
_G_MM_S2 = 9806.65
_N_PER_LBF = _LBM_IN_KG * _G_M_S2  # 4.4482216152605 N exactly
_N_PER_KIP = 1000.0 * _N_PER_LBF


@dataclass(frozen=True)
class UnitSystem:
    """
    Immutable definition of a dynamically consistent engineering unit system.

    All ``*_from_*`` factors multiply a value expressed in the canonical
    ``si_mm`` base unit (mm, N, MPa, tonne/mm³) to obtain the equivalent value
    in this unit system.
    """

    name: str
    length: str
    force: str
    stress: str
    moment: str
    udl: str
    mass: str
    density: str
    user_mass: str
    user_inertia: str
    user_mass_to_consistent: float
    gravity: float
    length_from_mm: float
    force_from_N: float
    stress_from_MPa: float
    density_from_tonne_mm3: float


def _make_unit_system(
    name: str,
    length: str,
    force: str,
    stress: str,
    moment: str,
    udl: str,
    mass: str,
    density: str,
    user_mass: str,
    user_inertia: str,
    user_mass_to_consistent: float,
    length_from_mm: float,
    force_from_N: float,
) -> UnitSystem:
    k_L = length_from_mm
    k_F = force_from_N
    return UnitSystem(
        name=name,
        length=length,
        force=force,
        stress=stress,
        moment=moment,
        udl=udl,
        mass=mass,
        density=density,
        user_mass=user_mass,
        user_inertia=user_inertia,
        user_mass_to_consistent=user_mass_to_consistent,
        gravity=_G_MM_S2 * k_L,
        length_from_mm=k_L,
        force_from_N=k_F,
        stress_from_MPa=k_F / (k_L ** 2),
        density_from_tonne_mm3=k_F / (k_L ** 4),
    )


SI_MM = _make_unit_system(
    name="si_mm",
    length="mm",
    force="N",
    stress="MPa",
    moment="N·mm",
    udl="N/mm",
    mass="tonne",
    density="tonne/mm³",
    user_mass="kg",
    user_inertia="kg·mm²",
    user_mass_to_consistent=1e-3,
    length_from_mm=1.0,
    force_from_N=1.0,
)

SI_M = _make_unit_system(
    name="si_m",
    length="m",
    force="N",
    stress="Pa",
    moment="N·m",
    udl="N/m",
    mass="kg",
    density="kg/m³",
    user_mass="kg",
    user_inertia="kg·m²",
    user_mass_to_consistent=1.0,
    length_from_mm=1e-3,
    force_from_N=1.0,
)

IMPERIAL_IN_LBF = _make_unit_system(
    name="imperial_in_lbf",
    length="in",
    force="lbf",
    stress="psi",
    moment="lbf·in",
    udl="lbf/in",
    mass="slinch",
    density="lbf·s²/in⁴",
    user_mass="lbm",
    user_inertia="lbm·in²",
    user_mass_to_consistent=1.0 / (_G_MM_S2 / _MM_PER_IN),
    length_from_mm=1.0 / _MM_PER_IN,
    force_from_N=1.0 / _N_PER_LBF,
)

IMPERIAL_IN_KIP = _make_unit_system(
    name="imperial_in_kip",
    length="in",
    force="kip",
    stress="ksi",
    moment="kip·in",
    udl="kip/in",
    mass="kip·s²/in",
    density="kip·s²/in⁴",
    user_mass="lbm",
    user_inertia="lbm·in²",
    user_mass_to_consistent=1e-3 / (_G_MM_S2 / _MM_PER_IN),
    length_from_mm=1.0 / _MM_PER_IN,
    force_from_N=1.0 / _N_PER_KIP,
)

IMPERIAL_FT_LBF = _make_unit_system(
    name="imperial_ft_lbf",
    length="ft",
    force="lbf",
    stress="psf",
    moment="lbf·ft",
    udl="lbf/ft",
    mass="slug",
    density="slug/ft³",
    user_mass="lbm",
    user_inertia="lbm·ft²",
    user_mass_to_consistent=1.0 / (_G_MM_S2 / _MM_PER_FT),
    length_from_mm=1.0 / _MM_PER_FT,
    force_from_N=1.0 / _N_PER_LBF,
)


UNIT_SYSTEMS = {
    # Canonical names
    "si_mm": SI_MM,
    "si_m": SI_M,
    "imperial_in_lbf": IMPERIAL_IN_LBF,
    "imperial_in_kip": IMPERIAL_IN_KIP,
    "imperial_ft_lbf": IMPERIAL_FT_LBF,
    # Convenient aliases
    "si": SI_MM,
    "metric": SI_MM,
    "imperial": IMPERIAL_IN_LBF,
    "in_lbf": IMPERIAL_IN_LBF,
    "us_in_lbf": IMPERIAL_IN_LBF,
    "in_kip": IMPERIAL_IN_KIP,
    "us_in_kip": IMPERIAL_IN_KIP,
    "ft_lbf": IMPERIAL_FT_LBF,
    "us_ft_lbf": IMPERIAL_FT_LBF,
}


def get_unit_system(units: Union[str, UnitSystem, None] = "si_mm") -> UnitSystem:
    """
    Resolve a unit system preset name or ``UnitSystem`` object.

    Parameters
    ----------
    units : str, UnitSystem, or None
        Unit system identifier (e.g. ``'si_mm'``, ``'si_m'``,
        ``'imperial_in_lbf'``, ``'imperial_in_kip'``, ``'imperial_ft_lbf'``).
        Defaults to ``'si_mm'`` when ``None``.
    """
    if units is None:
        return SI_MM
    if isinstance(units, UnitSystem):
        return units
    if not isinstance(units, str):
        raise TypeError(f"units must be a str, UnitSystem, or None; got {type(units).__name__}")

    key = units.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in UNIT_SYSTEMS:
        canonical = ["si_mm", "si_m", "imperial_in_lbf", "imperial_in_kip", "imperial_ft_lbf"]
        raise ValueError(f"Unknown unit system '{units}'. Valid options: {', '.join(canonical)}")
    return UNIT_SYSTEMS[key]


# ---------------------------------------------------------------------------
# Standalone unit conversion helper
# ---------------------------------------------------------------------------

# Factors convert 1 <unit> -> canonical SI_MM base unit (mm, mm², mm⁴, N, N·mm, N/mm, MPa, tonne, tonne/mm³)
_UNIT_CATEGORIES = {
    "length": {
        "mm": 1.0,
        "cm": 10.0,
        "m": 1000.0,
        "in": _MM_PER_IN,
        "ft": _MM_PER_FT,
    },
    "area": {
        "mm^2": 1.0,
        "cm^2": 100.0,
        "m^2": 1e6,
        "in^2": _MM_PER_IN ** 2,
        "ft^2": _MM_PER_FT ** 2,
    },
    "inertia": {
        "mm^4": 1.0,
        "cm^4": 1e4,
        "m^4": 1e12,
        "in^4": _MM_PER_IN ** 4,
        "ft^4": _MM_PER_FT ** 4,
    },
    "force": {
        "n": 1.0,
        "kn": 1e3,
        "mn": 1e6,
        "lbf": _N_PER_LBF,
        "kip": _N_PER_KIP,
    },
    "moment": {
        "n*mm": 1.0,
        "kn*mm": 1e3,
        "n*m": 1e3,
        "kn*m": 1e6,
        "mn*m": 1e9,
        "lbf*in": _N_PER_LBF * _MM_PER_IN,
        "lbf*ft": _N_PER_LBF * _MM_PER_FT,
        "kip*in": _N_PER_KIP * _MM_PER_IN,
        "kip*ft": _N_PER_KIP * _MM_PER_FT,
    },
    "udl": {
        "n/mm": 1.0,
        "n/m": 1e-3,
        "kn/m": 1.0,
        "kn/mm": 1e3,
        "lbf/in": _N_PER_LBF / _MM_PER_IN,
        "lbf/ft": _N_PER_LBF / _MM_PER_FT,
        "kip/in": _N_PER_KIP / _MM_PER_IN,
        "kip/ft": _N_PER_KIP / _MM_PER_FT,
    },
    "stress": {
        "pa": 1e-6,
        "kpa": 1e-3,
        "mpa": 1.0,
        "gpa": 1e3,
        "psi": _N_PER_LBF / (_MM_PER_IN ** 2),
        "ksi": _N_PER_KIP / (_MM_PER_IN ** 2),
        "psf": _N_PER_LBF / (_MM_PER_FT ** 2),
        "ksf": _N_PER_KIP / (_MM_PER_FT ** 2),
    },
    "mass": {
        "g": 1e-6,
        "kg": 1e-3,
        "tonne": 1.0,
        "lbm": _LBM_IN_KG * 1e-3,
        "slug": _N_PER_LBF / _MM_PER_FT,
        "slinch": _N_PER_LBF / _MM_PER_IN,
        "kip*s^2/in": _N_PER_KIP / _MM_PER_IN,
    },
    "density": {
        "tonne/mm^3": 1.0,
        "kg/m^3": 1e-12,
        "g/cm^3": 1e-9,
        "kg/mm^3": 1e-3,
        "lbm/in^3": (_LBM_IN_KG * 1e-3) / (_MM_PER_IN ** 3),
        "lbm/ft^3": (_LBM_IN_KG * 1e-3) / (_MM_PER_FT ** 3),
        "slug/ft^3": (_N_PER_LBF / _MM_PER_FT) / (_MM_PER_FT ** 3),
        "slinch/in^3": (_N_PER_LBF / _MM_PER_IN) / (_MM_PER_IN ** 3),
        "lbf*s^2/in^4": (_N_PER_LBF / _MM_PER_IN) / (_MM_PER_IN ** 3),
        "kip*s^2/in^4": (_N_PER_KIP / _MM_PER_IN) / (_MM_PER_IN ** 3),
    },
}

_UNIT_SYNONYMS = {
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "inch": "in",
    "inches": "in",
    "foot": "ft",
    "feet": "ft",
    "lb": "lbf",
    "lbs": "lbf",
    "pound": "lbf",
    "pounds": "lbf",
    "kips": "kip",
    "t": "tonne",
    "tonnes": "tonne",
    "metric_ton": "tonne",
    "blob": "slinch",
    "in*lbf": "lbf*in",
    "ft*lbf": "lbf*ft",
    "in*kip": "kip*in",
    "ft*kip": "kip*ft",
    "mm*n": "n*mm",
    "m*n": "n*m",
    "mm*kn": "kn*mm",
    "m*kn": "kn*m",
    "m*mn": "mn*m",
    "n/mm^2": "mpa",
    "n/m^2": "pa",
    "lbf/in^2": "psi",
    "kip/in^2": "ksi",
    "lbf/ft^2": "psf",
    "kip/ft^2": "ksf",
}


def _normalize_unit(unit: str) -> str:
    s = unit.strip().lower()
    s = s.replace("²", "^2").replace("³", "^3").replace("⁴", "^4")
    s = s.replace("·", "*").replace("∙", "*").replace("•", "*")
    s = s.replace(" ", "")
    if "*" in s:
        s = s.replace("-", "*")
    elif "-" in s:
        parts = s.split("-")
        if len(parts) == 2 and all(p in _UNIT_SYNONYMS or p in ("n", "kn", "mn", "mm", "m", "lbf", "kip", "in", "ft") for p in parts):
            s = "*".join(parts)
    if s in _UNIT_SYNONYMS:
        s = _UNIT_SYNONYMS[s]
    return s


def _lookup_unit(unit: str):
    norm = _normalize_unit(unit)
    for category, table in _UNIT_CATEGORIES.items():
        if norm in table:
            return category, table[norm]
    raise ValueError(f"Unknown unit '{unit}'.")


def convert_units(value: Union[float, int, np.ndarray], from_unit: str, to_unit: str):
    """
    Convert a scalar or NumPy array between compatible engineering units.

    Supports length, area, inertia, force, moment, distributed load (udl),
    stress, mass, and density units (SI and US Imperial).

    Examples
    --------
    >>> convert_units(12.0, 'ft', 'in')
    144.0
    >>> convert_units(200000.0, 'MPa', 'ksi')  # ~29007.5 ksi
    """
    src_cat, src_factor = _lookup_unit(from_unit)
    dst_cat, dst_factor = _lookup_unit(to_unit)
    if src_cat != dst_cat:
        raise ValueError(
            f"Incompatible unit conversion: '{from_unit}' ({src_cat}) cannot be converted to '{to_unit}' ({dst_cat})."
        )
    return value * (src_factor / dst_factor)
