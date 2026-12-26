# Changelog

All notable changes to `beam_fea` are documented in this file.

The format follows [Semantic Versioning](https://semver.org). Because `beam_fea/_version.py` reads the top version entry directly from this file, updating `CHANGELOG.md` automatically updates `beam_fea.__version__`.

---

## [v1.2.0] - 2026-12-26

- **Feature (Unit Systems)**: Added lightweight, zero-overhead `UnitSystem` preset module (`beam_fea/units.py`) with 5 dynamically consistent presets: `si_mm` (default), `si_m`, `imperial_in_lbf`, `imperial_in_kip`, and `imperial_ft_lbf`, plus `get_unit_system()` and `convert_units()` helper.
- **Feature (Material & Laminate Scaling)**: Added `Material.to_units()`, `get_material(name, units=...)`, `Ply.to_units()`, and `Laminate.to_units()`; tagged built-in presets with `_unit_system='si_mm'`.
- **Feature (Auto-Conversion & Safety Warnings)**: `PropertySet.resolve(..., units=...)` auto-converts tagged built-in materials when mismatched with the solver's unit system and warns on custom materials whose `E`/`rho` appear unscaled (`properties.py`).
- **Feature (AISC W-Shapes)**: Added `AISC_W_SHAPES` and `get_aisc_section(designation, units=...)` for standard US wide-flange sections (`cross_sections.py`).
- **Feature (Unit-Aware Loads & Reporting)**: Wired `units` through `BeamSolver(..., units=...)`, `AnalysisEngine`, `LumpedMass` (supporting `lbm`/`kg` and `is_consistent=True`), `ResultsEngine.verify_equilibrium()`, `smart_units()`, `BeamVisualizer`, `diagrams.py`, `BeamReportGenerator`, and `BatchReportGenerator` (also displaying total structural mass in `user_mass` units rather than raw consistent mass).
- **Tests**: Added `tests/test_units.py` (16 tests verifying exact cross-system static/modal equivalence across all 5 presets, auto-conversion/warnings, Imperial `LumpedMass`, AISC shapes, `convert_units()`, `smart_units()`, and Imperial Markdown reports); total test suite: **199 passing**.

## [v1.1.2] - 2026-12-26

- **Bugfix (Modal Mass Units)**: Converted all 20 built-in presets in `MATERIAL_LIBRARY` from `kg/mm³` (`e-6`) to dynamically consistent `tonne/mm³` (`e-9`) for the N–mm–s–tonne–MPa unit system (`materials.py`).
- **Bugfix (Lumped Mass Units)**: Scaled `LumpedMass` `m` (`kg`) and `Izz` (`kg·mm²`) by `1e-3` to consistent `tonne` and `tonne·mm²` when assembling the global mass matrix `M` (`loads.py`), matching the existing `kg`-based gravity force calculation.
- **Docs & Examples**: Updated density unit labels to `tonne/mm³` in `materials.py`, `report_generator.py`, `element_matrices.py`, `examples/ex05_composite_beam.py`, `examples/ex06_anisotropic_coupling.py`, `scripts/visual_test_configurations.py`, and `README.md`.
- **Tests**: Added consistent density checks in `tests/test_materials.py`, exact Euler-Bernoulli fundamental frequency check in `tests/test_integration.py`, and exact SDOF lumped-mass cantilever frequency check in `tests/test_lumped_mass.py` (**183 passing**).

## [v1.1.1] - 2026-12-21

- **Bugfix (Stress Recovery)**: Fixed `StressEngine.calculate()` to use exact cross-section properties (`A`, `I_y`, `t_yz`, `Q_yz`, via `parent_section`) for isotropic beams instead of a solid rectangular laminate wrapper, populate 2D principal stresses (`sigma_1`, `sigma_2`), and avoid writing `solver.laminate_results` for isotropic models (`post_processing.py`).
- **Bugfix (Peak Summary)**: Fixed `ResultsEngine.get_peak_summary()` to evaluate isotropic failure criteria (`VonMisesCriterion`, `TrescaCriterion`, `MaxPrincipalStressCriterion`) using actual peak stress components (`sigma_x`, `tau_xy`) on the critical element instead of defaulting to composite Tsai-Wu (`post_processing.py`).
- **Bugfix (Composites)**: Fixed `Laminate.get_sectional_stiffness()` narrow-beam coupling stiffness to invert the exact 2×2 `[a11, b11; b11, d11]` compliance sub-matrix (`composites.py`).
- **Physics (Rotatory Inertia)**: Added exact through-thickness rotatory inertia $\int \rho(z) z^2 \, dA$ via `get_rotatory_inertia()` for sandwich/hybrid laminates and isotropic materials (`composites.py`, `materials.py`, `properties.py`, `assembly.py`, `element_matrices.py`).
- **Bugfix (Cross-Sections)**: Fixed `RectangularSection` St. Venant torsion constant $J$ (removed extra `/ 3`, ordered `max/min` dimensions), `BoxSection` mid-plane perimeter, and `CChannelSection.get_stress_profile()` centroid alignment (`cross_sections.py`).
- **Bugfix (Angled Loads)**: Added global-to-local rotation for coordinate-based `PointLoad(x=...)` and `ConcentratedMoment(x=...)` on inclined elements (`loads.py`).
- **UX & Docs**: Added 2D planar analysis warnings for asymmetric `LSection` and `CChannelSection` (`properties.py`), corrected mass density docstrings to `tonne/mm³` / `tonne/mm` (`materials.py`, `element_matrices.py`), and documented Timoshenko equivalent nodal load note (`element_matrices.py`).
- **Tests**: Added `tests/test_physics_accuracy.py` (10 quantitative analytical checks); total test suite: **181 passing**.

## [v1.1.0] - 2026-12-21

- **Bug Fixes**: Applied global-to-local direction cosine transformation for distributed loads on angled elements (`loads.py`, `post_processing.py`); fixed dense boundary condition coupling subtraction (`boundary_conditions.py`); corrected C-channel centroid and thin-walled box torsional constant (`cross_sections.py`).
- **Performance**: Switched mesh generation to $O(N)$ pre-allocated arrays (`mesh.py`), removed $O(N^3)$ SVD condition-number check from the dense solver fallback (`static_analysis.py`), added `@functools.lru_cache` memoization for cross-section properties (`cross_sections.py`), and cached peak summary recovery (`post_processing.py`).
- **Architecture & Composites**: Decomposed `report_generator.py` into `batch_report.py`, `diagrams.py`, and streamlined `report_generator.py`; modularized `StressEngine.calculate()`; unified failure criteria evaluation on Safety Factor (SF) and Margin of Safety (MoS) by delegating `Ply.calculate_safety_factor()` to `failure_criteria.py`.
- **Testing & Packaging**: Expanded test suite to 171 passing tests (angled-load verification, report content validation, parametrized cross-section and failure-criteria invariants, `tmp_path` isolation); added `LICENSE` and simplified to a single-repo trunk-based workflow on `main`.

## [v1.0.0] - 2026-02-08

### Initial Public Release

- Sparse CSR matrix assembly with `spsolve` / ARPACK backend.
- Internal force (shear, moment) recovery via statically consistent element shape function superposition.
- Engineering material library (20+ pre-defined entries).
- Graded, curved, and multi-span mesh generation.
- Euler-Bernoulli and Timoshenko element formulations.
- Markdown report generation with saved PNG plots.
