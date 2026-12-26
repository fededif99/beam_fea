"""
plot_style.py
=============
Standardised plot settings and unit-scaling utilities for Beam FEA visualizations.

Provides:
- PlotStyle  : dataclass with colours, sizes, and line settings used by all plots
- smart_units: helper that chooses a human-readable scale + unit label
               based on magnitude (e.g. 'mm' vs 'm', 'N' vs 'kN', 'N·mm' vs 'kN·m')
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class PlotStyle:
    """
    Central repository for matplotlib styling constants used across all
    Beam FEA plots.  Import once and pass to a plotting function, or use
    the module-level default instance ``DEFAULT_STYLE``.

    Colours follow an accessible palette with distinct roles:
    - primary (blue)        – shear force, structure beam line
    - moment (green)        – bending moment fill
    - max (red)             – peak-value markers and dotted lines
    - bc (dark green)       – boundary condition symbols
    - load (dark red)       – transverse point-load arrows
    - load_fx (orange)      – axial point-load arrows
    - udl (purple)          – distributed load combs
    - moment_load (amber)   – concentrated moment arcs
    """

    # --- Figure sizes ---------------------------------------------------
    dpi: int = 150
    figsize_wide: Tuple[int, int] = field(default_factory=lambda: (14, 5))
    figsize_structure: Tuple[int, int] = field(default_factory=lambda: (14, 6))
    figsize_square: Tuple[int, int] = field(default_factory=lambda: (8, 8))

    # --- Line / fill weights --------------------------------------------
    line_width: float = 3.0
    beam_line_width: float = 3.0
    fill_alpha: float = 0.3
    grid_alpha: float = 0.3
    
    # --- Component Line Weights -----------------------------------------
    bc_line_width: float = 2.5
    bc_hatch_width: float = 1.0
    load_line_width: float = 2.25
    load_mutation_scale: float = 20.0
    reaction_line_width: float = 2.25
    reaction_mutation_scale: float = 20.0

    # --- Font sizes & Positioning ---------------------------------------
    title_fontsize: int = 18
    label_fontsize: int = 12
    tick_fontsize: int = 12
    annotation_fontsize: int = 12
    
    # Text annotation offsets (multipliers of arrow_scale or radius)
    annot_offset_fy_vert: float = 1.0    # Vertical offset for Fy labels
    annot_offset_fy_horz: float = 1.5   # Horizontal offset from arrow shaft
    annot_offset_fx_vert: float = 0.2    # Vertical offset from horz arrow shaft
    annot_offset_fx_horz: float = 0.5    # Horizontal gap from tip
    annot_offset_mz: float = 1.5         # Radial offset for moment labels
    annot_offset_udl: float = 0.25       # Vertical offset for UDL labels

    # --- Colours --------------------------------------------------------
    colour_primary: str = "#2563EB"       # blue  – shear / beam
    colour_moment: str = "#16A34A"        # green – bending moment
    colour_zero_line: str = "#111827"     # near-black – datum lines
    colour_max: str = "#DC2626"           # red   – max marker & dotted line

    colour_bc: str = "#15803D"            # dark green – support glyphs
    colour_bc_hatch: str = "#166534"      # slightly darker for hatch
    colour_load: str = "#B91C1C"          # dark red   – Fy arrows
    colour_load_fx: str = "#EA580C"       # orange     – Fx arrows
    colour_udl: str = "#7C3AED"           # purple     – distributed load
    colour_moment_load: str = "#D97706"   # amber      – concentrated moment arcs

    colour_deformed: str = "#DC2626"      # red   – deformed shape
    colour_undeformed: str = "#2563EB"    # blue  – undeformed (ghost)


# Module-level default instance – import and use directly
DEFAULT_STYLE = PlotStyle()


# ---------------------------------------------------------------------------
# Smart unit scaling
# ---------------------------------------------------------------------------

def smart_units(value_max: float, quantity: str, units=None) -> Tuple[float, str]:
    """
    Choose a human-readable scale factor and unit label for a given quantity.

    Parameters
    ----------
    value_max : float
        Maximum absolute value of the quantity in the active unit system's
        base units (defaults to ``'si_mm'``: mm, N, N·mm, MPa, N/mm).
    quantity : str
        One of ``'length'``, ``'force'``, ``'moment'``, ``'stress'``,
        ``'udl'`` (distributed load).
    units : str, UnitSystem, or None, optional
        Active unit system preset (default ``'si_mm'``).

    Returns
    -------
    scale : float
        Multiply raw values by ``1/scale`` before plotting.
    label : str
        Unit string for axis labels (e.g. ``'kN'``, ``'kN·m'``, ``'kip·ft'``).

    Examples
    --------
    >>> scale, label = smart_units(15000, 'length')                    # => (1000, 'm')
    >>> scale, label = smart_units(85000, 'force')                     # => (1000, 'kN')
    >>> scale, label = smart_units(5e7, 'moment')                      # => (1e6, 'kN·m')
    >>> scale, label = smart_units(24000, 'moment', 'imperial_in_lbf') # => (12000, 'kip·ft')
    """
    from .units import get_unit_system

    u = get_unit_system(units)
    abs_val = abs(value_max)

    if u.name == 'si_mm':
        if quantity == 'length':
            return (1_000.0, 'm') if abs_val >= 1_000 else (1.0, 'mm')
        if quantity == 'force':
            return (1_000.0, 'kN') if abs_val >= 1_000 else (1.0, 'N')
        if quantity == 'moment':
            if abs_val >= 1_000_000:
                return 1_000_000.0, 'kN·m'
            if abs_val >= 1_000:
                return 1_000.0, 'kN·mm'
            return 1.0, 'N·mm'
        if quantity == 'stress':
            return 1.0, 'MPa'
        if quantity == 'udl':
            # N/mm → kN/m (1 N/mm = 1 kN/m)
            return (1.0, 'kN/m') if abs_val >= 1 else (1.0, 'N/mm')
        return 1.0, ''

    if u.name == 'si_m':
        if quantity == 'length':
            return (1_000.0, 'km') if abs_val >= 1_000 else (1.0, 'm')
        if quantity == 'force':
            return (1_000.0, 'kN') if abs_val >= 1_000 else (1.0, 'N')
        if quantity == 'moment':
            if abs_val >= 1_000_000:
                return 1_000_000.0, 'MN·m'
            if abs_val >= 1_000:
                return 1_000.0, 'kN·m'
            return 1.0, 'N·m'
        if quantity == 'stress':
            if abs_val >= 1e9:
                return 1e9, 'GPa'
            if abs_val >= 1e6:
                return 1e6, 'MPa'
            if abs_val >= 1e3:
                return 1e3, 'kPa'
            return 1.0, 'Pa'
        if quantity == 'udl':
            return (1_000.0, 'kN/m') if abs_val >= 1_000 else (1.0, 'N/m')
        return 1.0, ''

    if u.name == 'imperial_in_lbf':
        if quantity == 'length':
            return (12.0, 'ft') if abs_val >= 36.0 else (1.0, 'in')
        if quantity == 'force':
            return (1_000.0, 'kip') if abs_val >= 1_000.0 else (1.0, 'lbf')
        if quantity == 'moment':
            if abs_val >= 12_000.0:
                return 12_000.0, 'kip·ft'
            if abs_val >= 1_000.0:
                return 1_000.0, 'kip·in'
            return 1.0, 'lbf·in'
        if quantity == 'stress':
            return (1_000.0, 'ksi') if abs_val >= 1_000.0 else (1.0, 'psi')
        if quantity == 'udl':
            return (1_000.0 / 12.0, 'kip/ft') if abs_val >= 100.0 else (1.0, 'lbf/in')
        return 1.0, ''

    if u.name == 'imperial_in_kip':
        if quantity == 'length':
            return (12.0, 'ft') if abs_val >= 36.0 else (1.0, 'in')
        if quantity == 'force':
            return 1.0, 'kip'
        if quantity == 'moment':
            return (12.0, 'kip·ft') if abs_val >= 24.0 else (1.0, 'kip·in')
        if quantity == 'stress':
            return 1.0, 'ksi'
        if quantity == 'udl':
            return (1.0 / 12.0, 'kip/ft') if abs_val >= 0.1 else (1.0, 'kip/in')
        return 1.0, ''

    if u.name == 'imperial_ft_lbf':
        if quantity == 'length':
            return 1.0, 'ft'
        if quantity == 'force':
            return (1_000.0, 'kip') if abs_val >= 1_000.0 else (1.0, 'lbf')
        if quantity == 'moment':
            return (1_000.0, 'kip·ft') if abs_val >= 1_000.0 else (1.0, 'lbf·ft')
        if quantity == 'stress':
            return (1_000.0, 'ksf') if abs_val >= 1_000.0 else (1.0, 'psf')
        if quantity == 'udl':
            return (1_000.0, 'kip/ft') if abs_val >= 1_000.0 else (1.0, 'lbf/ft')
        return 1.0, ''

    # Generic fallback for any custom UnitSystem
    fallback = {
        'length': u.length,
        'force': u.force,
        'moment': u.moment,
        'stress': u.stress,
        'udl': u.udl,
    }
    return 1.0, fallback.get(quantity, '')


if __name__ == "__main__":
    print("PlotStyle module")
    style = PlotStyle()
    print(f"  Primary colour : {style.colour_primary}")
    print(f"  Default DPI    : {style.dpi}")
    print()
    tests = [
        (500, 'length'), (15000, 'length'),
        (800, 'force'), (85000, 'force'),
        (500, 'moment'), (2e5, 'moment'), (8e7, 'moment'),
        (150, 'stress'),
        (0.5, 'udl'), (2.5, 'udl'),
    ]
    for val, qty in tests:
        scale, label = smart_units(val, qty)
        print(f"  smart_units({val:>10}, {qty:<8})  →  ÷{scale:.0f}  [{label}]")
