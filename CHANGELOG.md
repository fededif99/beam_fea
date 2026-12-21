# Changelog

All notable changes to `beam_fea` are documented in this file.

The format follows [Semantic Versioning](https://semver.org). Because `beam_fea/_version.py` reads the top version entry directly from this file, updating `CHANGELOG.md` automatically updates `beam_fea.__version__`.

---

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
