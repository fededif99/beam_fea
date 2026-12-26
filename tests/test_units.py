"""
tests/test_units.py
===================
Verification tests for lightweight UnitSystem support:
- Exact cross-system static & modal equivalence across all 5 presets
  (si_mm, si_m, imperial_in_lbf, imperial_in_kip, imperial_ft_lbf)
- Built-in material auto-conversion and unscaled custom material warning
- Unit-aware LumpedMass (lbm/kg gravity and consistent mass matrix)
- convert_units(), get_aisc_section(), Ply.to_units(), Laminate.to_units()
- smart_units() scaling tables and Imperial Markdown report content
"""

import pytest
import numpy as np

from beam_fea import (
    BeamSolver,
    Mesh,
    LoadCase,
    BoundaryConditionSet,
    Material,
    get_material,
    rectangular,
    get_aisc_section,
    AISC_W_SHAPES,
    UnitSystem,
    get_unit_system,
    convert_units,
    UNIT_SYSTEMS,
    SI_MM,
    SI_M,
    IMPERIAL_IN_LBF,
    IMPERIAL_IN_KIP,
    IMPERIAL_FT_LBF,
    smart_units,
)
from beam_fea.composites import Ply, Laminate
from beam_fea.post_processing import ResultsEngine


class TestUnitSystemPresetsAndConverter:
    def test_preset_lookup_and_aliases(self):
        assert get_unit_system(None) is SI_MM
        assert get_unit_system("si_mm") is SI_MM
        assert get_unit_system("si_m") is SI_M
        assert get_unit_system("imperial_in_lbf") is IMPERIAL_IN_LBF
        assert get_unit_system("imperial") is IMPERIAL_IN_LBF
        assert get_unit_system("in_kip") is IMPERIAL_IN_KIP
        assert get_unit_system("ft-lbf") is IMPERIAL_FT_LBF
        assert get_unit_system(IMPERIAL_IN_KIP) is IMPERIAL_IN_KIP

        with pytest.raises(ValueError, match="Unknown unit system"):
            get_unit_system("furlongs_firkins")

        with pytest.raises(TypeError):
            get_unit_system(123)

    def test_dynamic_consistency_all_presets(self):
        """For every preset, 1 unit of user_mass weighs user_mass_to_consistent * gravity."""
        for name in ["si_mm", "si_m", "imperial_in_lbf", "imperial_in_kip", "imperial_ft_lbf"]:
            u = get_unit_system(name)
            # Stress consistency: (F / L^2)
            assert u.stress_from_MPa == pytest.approx(u.force_from_N / (u.length_from_mm ** 2), rel=1e-14)
            # Density consistency: (F * s^2 / L^4)
            assert u.density_from_tonne_mm3 == pytest.approx(u.force_from_N / (u.length_from_mm ** 4), rel=1e-14)
            # Gravity consistency: F_weight = m_user_to_consistent * g
            w_unit = u.user_mass_to_consistent * u.gravity
            if u.name == "si_mm":
                assert w_unit == pytest.approx(9.80665, rel=1e-12)
            elif u.name == "si_m":
                assert w_unit == pytest.approx(9.80665, rel=1e-12)
            elif u.name in ("imperial_in_lbf", "imperial_ft_lbf"):
                assert w_unit == pytest.approx(1.0, rel=1e-12)
            elif u.name == "imperial_in_kip":
                assert w_unit == pytest.approx(1e-3, rel=1e-12)

    def test_convert_units_common_and_errors(self):
        assert convert_units(12.0, "ft", "in") == pytest.approx(144.0, rel=1e-12)
        assert convert_units(1.0, "in", "mm") == pytest.approx(25.4, rel=1e-12)
        assert convert_units(200000.0, "MPa", "ksi") == pytest.approx(29007.547546, rel=1e-6)
        assert convert_units(1.0, "kip", "lbf") == pytest.approx(1000.0, rel=1e-12)
        assert convert_units(1.0, "kip·ft", "lbf·in") == pytest.approx(12000.0, rel=1e-12)
        assert convert_units(1.0, "N/mm", "kN/m") == pytest.approx(1.0, rel=1e-12)
        assert convert_units(1.0, "lbf/in", "lbf/ft") == pytest.approx(12.0, rel=1e-12)
        assert convert_units(7850.0, "kg/m^3", "tonne/mm^3") == pytest.approx(7.85e-9, rel=1e-12)

        arr = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(convert_units(arr, "ft", "in"), [12.0, 24.0, 36.0])

        with pytest.raises(ValueError, match="Incompatible unit conversion"):
            convert_units(10.0, "ft", "lbf")

        with pytest.raises(ValueError, match="Unknown unit"):
            convert_units(10.0, "parsec", "mm")


class TestCrossSystemEquivalence:
    @pytest.mark.parametrize(
        "unit_name",
        ["si_mm", "si_m", "imperial_in_lbf", "imperial_in_kip", "imperial_ft_lbf"],
    )
    def test_static_and_modal_equivalence(self, unit_name):
        """
        Solve the exact same physical cantilever beam in every unit system and
        verify identical physical deflection, stresses, SF, and natural frequencies.
        """
        # Reference physical beam (si_mm)
        L_mm, b_mm, h_mm, P_N = 1000.0, 50.0, 100.0, -5000.0
        ref_mat = get_material("steel_a36")
        ref_mesh = Mesh.from_path([(0.0, 0.0), (L_mm, 0.0)], elements_per_segment=10)
        ref_sec = rectangular(b_mm, h_mm)
        ref_bc = BoundaryConditionSet()
        ref_bc.fixed_support(0)
        ref_lc = LoadCase("Tip")
        ref_lc.point_load(node=10, fy=P_N)

        ref_solver = BeamSolver(ref_mesh, ref_mat, ref_sec, element_type="timoshenko", units="si_mm")
        ref_solver.solve_static(ref_lc, ref_bc)
        ref_freqs, _ = ref_solver.solve_modal(ref_bc, num_modes=3)
        ref_peaks = ResultsEngine.get_peak_summary(ref_solver)

        # Target unit system
        u = get_unit_system(unit_name)
        mat = get_material("steel_a36", units=u)
        mesh = Mesh.from_path([(0.0, 0.0), (L_mm * u.length_from_mm, 0.0)], elements_per_segment=10)
        sec = rectangular(b_mm * u.length_from_mm, h_mm * u.length_from_mm)
        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("Tip")
        lc.point_load(node=10, fy=P_N * u.force_from_N)

        solver = BeamSolver(mesh, mat, sec, element_type="timoshenko", units=u)
        solver.solve_static(lc, bc)
        freqs, _ = solver.solve_modal(bc, num_modes=3)
        peaks = ResultsEngine.get_peak_summary(solver)

        # Compare converted physical quantities
        assert peaks["max_deflection"] / u.length_from_mm == pytest.approx(
            ref_peaks["max_deflection"], rel=1e-6
        )
        assert peaks["max_von_mises"] / u.stress_from_MPa == pytest.approx(
            ref_peaks["max_von_mises"], rel=1e-6
        )
        assert peaks["max_shear"] / u.force_from_N == pytest.approx(
            ref_peaks["max_shear"], rel=1e-6
        )
        assert peaks["sf"] == pytest.approx(ref_peaks["sf"], rel=1e-6)
        # Frequencies (Hz) are independent of length/force units!
        np.testing.assert_allclose(freqs, ref_freqs, rtol=1e-6)


class TestMaterialAutoConversionAndWarnings:
    def test_get_material_default_identity_and_conversion(self):
        steel_default = get_material("steel")
        steel_si_mm = get_material("steel", units="si_mm")
        assert steel_default is steel_si_mm

        steel_imp = get_material("steel_a36", units="imperial_in_lbf")
        assert steel_imp.E == pytest.approx(convert_units(200000.0, "MPa", "psi"), rel=1e-12)
        assert steel_imp.rho == pytest.approx(convert_units(7.85e-9, "tonne/mm^3", "lbf*s^2/in^4"), rel=1e-12)
        assert "psi" in str(steel_imp)
        assert "lbf·s²/in⁴" in str(steel_imp)

    def test_builtin_material_auto_converted_with_warning(self):
        L_in = 40.0
        mesh = Mesh.from_path([(0.0, 0.0), (L_in, 0.0)], elements_per_segment=8)
        sec = rectangular(2.0, 4.0)
        steel_si = get_material("steel_a36")  # si_mm

        with pytest.warns(UserWarning, match="automatically converted"):
            solver_auto = BeamSolver(mesh, steel_si, sec, units="imperial_in_lbf")

        steel_imp = get_material("steel_a36", units="imperial_in_lbf")
        solver_explicit = BeamSolver(mesh, steel_imp, sec, units="imperial_in_lbf")

        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("Tip")
        lc.point_load(node=8, fy=-1000.0)

        d_auto = solver_auto.solve_static(lc, bc)
        d_exp = solver_explicit.solve_static(lc, bc)
        np.testing.assert_allclose(d_auto, d_exp, rtol=1e-9, atol=1e-12)

        f_auto, _ = solver_auto.solve_modal(bc, num_modes=2)
        f_exp, _ = solver_explicit.solve_modal(bc, num_modes=2)
        np.testing.assert_allclose(f_auto, f_exp, rtol=1e-9, atol=1e-12)

    def test_unscaled_custom_material_warns(self):
        mesh = Mesh.from_path([(0.0, 0.0), (120.0, 0.0)], elements_per_segment=4)
        sec = rectangular(4.0, 8.0)
        # Custom untagged material with SI_MM steel numbers passed to imperial_in_kip
        bad_mat = Material(name="UnscaledSteel", E=200000.0, nu=0.3, rho=7.85e-9)
        with pytest.warns(UserWarning, match="may not be scaled"):
            BeamSolver(mesh, bad_mat, sec, units="imperial_in_kip")


class TestLumpedMassAndCompositesAndAISC:
    def test_lumped_mass_imperial_gravity_and_modal_equivalence(self):
        m_lbm = 50.0
        m_kg = convert_units(m_lbm, "lbm", "kg")
        L_mm = 1000.0
        L_in = convert_units(L_mm, "mm", "in")

        # Reference SI (mm) — real steel density keeps M well-conditioned
        mesh_si = Mesh.from_path([(0.0, 0.0), (L_mm, 0.0)], elements_per_segment=10)
        mat_si = get_material("steel_a36", units="si_mm")
        sec_si = rectangular(50.0, 100.0)
        bc_si = BoundaryConditionSet()
        bc_si.fixed_support(0)
        lc_si = LoadCase("TipMass")
        lc_si.lumped_mass(node=10, m=m_kg, apply_gravity=True)
        solver_si = BeamSolver(mesh_si, mat_si, sec_si, units="si_mm")
        solver_si.solve_static(lc_si, bc_si)
        f_si, _ = solver_si.solve_modal(bc_si, num_modes=1, load_case=lc_si)

        # Imperial (in-lbf)
        mesh_imp = Mesh.from_path([(0.0, 0.0), (L_in, 0.0)], elements_per_segment=10)
        mat_imp = mat_si.to_units("imperial_in_lbf", source_units="si_mm")
        sec_imp = rectangular(convert_units(50.0, "mm", "in"), convert_units(100.0, "mm", "in"))
        bc_imp = BoundaryConditionSet()
        bc_imp.fixed_support(0)
        lc_imp = LoadCase("TipMass")
        lc_imp.lumped_mass(node=10, m=m_lbm, apply_gravity=True)
        solver_imp = BeamSolver(mesh_imp, mat_imp, sec_imp, units="imperial_in_lbf")
        solver_imp.solve_static(lc_imp, bc_imp)
        f_imp, _ = solver_imp.solve_modal(bc_imp, num_modes=1, load_case=lc_imp)

        # 50 lbm weighs exactly 50 lbf under standard gravity
        assert solver_imp.reactions[1] == pytest.approx(50.0, rel=1e-6)
        eq = solver_imp.verify_equilibrium()
        assert abs(eq["residual_fy"]) < 1e-5
        assert f_imp[0] == pytest.approx(f_si[0], rel=1e-6)

    def test_aisc_w_shapes(self):
        for designation in AISC_W_SHAPES:
            sec_in = get_aisc_section(designation, units="imperial_in_lbf")
            sec_mm = get_aisc_section(designation, units="si_mm")
            assert sec_mm.A == pytest.approx(sec_in.A * (25.4 ** 2), rel=1e-12)
            assert sec_mm.Iy == pytest.approx(sec_in.Iy * (25.4 ** 4), rel=1e-12)

        with pytest.raises(ValueError, match="not found"):
            get_aisc_section("W99X999")

    def test_laminate_and_ply_to_units(self):
        ply_si = Ply(
            E1=140000.0, E2=10000.0, nu12=0.3, G12=5000.0, thickness=1.0,
            G13=4000.0, G23=3500.0, rho=1.6e-9,
            Xt=1500.0, Xc=1200.0, Yt=50.0, Yc=250.0, S=70.0,
            name="CarbonUD",
        )
        lam_si = Laminate("Sym", stack=[(ply_si, [0, 90, 90, 0])])
        lam_imp = lam_si.to_units("imperial_in_lbf", source_units="si_mm")

        assert lam_imp.total_thickness == pytest.approx(lam_si.total_thickness / 25.4, rel=1e-12)
        assert lam_imp.plies[0][0].E1 == pytest.approx(
            convert_units(140000.0, "MPa", "psi"), rel=1e-12
        )
        assert lam_imp.plies[0][0].rho == pytest.approx(
            convert_units(1.6e-9, "tonne/mm^3", "lbf*s^2/in^4"), rel=1e-12
        )


class TestSmartUnitsAndImperialReport:
    def test_smart_units_scaling(self):
        assert smart_units(15000, "length") == (1000.0, "m")
        assert smart_units(15000, "length", "si_mm") == (1000.0, "m")
        assert smart_units(120.0, "length", "imperial_in_lbf") == (12.0, "ft")
        assert smart_units(24.0, "length", "imperial_in_lbf") == (1.0, "in")
        assert smart_units(2500.0, "force", "imperial_in_lbf") == (1000.0, "kip")
        assert smart_units(24000.0, "moment", "imperial_in_lbf") == (12000.0, "kip·ft")
        assert smart_units(5000.0, "stress", "imperial_in_lbf") == (1000.0, "ksi")
        assert smart_units(500.0, "stress", "imperial_in_lbf") == (1.0, "psi")
        assert smart_units(25.0, "moment", "imperial_in_kip") == (12.0, "kip·ft")
        assert smart_units(2e6, "stress", "si_m") == (1e6, "MPa")
        assert smart_units(5000.0, "stress", "imperial_ft_lbf") == (1000.0, "ksf")

    def test_imperial_report_labels(self, tmp_path):
        L_in = 120.0  # 10 ft
        mesh = Mesh.from_path([(0.0, 0.0), (L_in, 0.0)], elements_per_segment=10)
        mat = get_material("steel_a36", units="imperial_in_lbf")
        sec = get_aisc_section("W8X31", units="imperial_in_lbf")

        solver = BeamSolver(mesh, mat, sec, units="imperial_in_lbf")
        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("ImperialTip")
        lc.point_load(node=10, fy=-1000.0)

        solver.solve_static(lc, bc)
        solver.solve_modal(bc, num_modes=2)

        report_file = tmp_path / "imperial_report.md"
        solver.generate_report(str(report_file))

        content = report_file.read_text(encoding="utf-8")
        assert "`imperial_in_lbf`" in content
        assert "psi" in content
        assert "lbf" in content
        assert "in²" in content
        assert "in⁴" in content
        assert "lbm" in content
        assert "MPa" not in content
        assert "tonne/mm³" not in content
