"""
tests/test_physics_accuracy.py
==============================
Quantitative verification tests for mathematical and physical accuracy fixes:
- Isotropic stress recovery for non-rectangular sections (I-beam, T-beam)
- Principal stresses (Mohr's circle) and isotropic get_peak_summary() SF
- Narrow asymmetric laminate 2x2 compliance inverse (EA, EI, ES)
- Exact composite rotatory inertia for sandwich panels
- Rectangular & box St. Venant / Bredt torsional constants (J)
- C-channel stress profile centroid alignment & asymmetric section warnings
- Angled PointLoad(x=...) and ConcentratedMoment(x=...) equilibrium
"""

import pytest
import numpy as np

from beam_fea import (
    BeamSolver,
    Mesh,
    LoadCase,
    BoundaryConditionSet,
    get_material,
    Material,
    RectangularSection,
    BoxSection,
    IBeamSection,
    TBeamSection,
    CChannelSection,
    LSection,
    rectangular,
)
from beam_fea.composites import Ply, Laminate
from beam_fea.post_processing import ResultsEngine


class TestIsotropicStressRecovery:
    def test_ibeam_bending_shear_principal_and_peak_summary(self):
        L = 1000.0
        P = -5000.0  # N downward at tip
        mesh = Mesh.from_path([(0.0, 0.0), (L, 0.0)], elements_per_segment=10)
        mat = Material(name="steel", E=200000.0, nu=0.3, rho=7.85e-9, yield_strength=250.0, ultimate_strength=400.0)
        sec = IBeamSection(flange_width=100.0, total_height=200.0, web_thickness=8.0, flange_thickness=12.0).properties()

        solver = BeamSolver(mesh, mat, sec)
        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("TipLoad")
        lc.point_load(node=10, fy=P)
        solver.solve_static(lc, bc)

        stresses = solver.calculate_stresses(num_x_points=11, num_y_points=41, num_z_points=21)

        # Isotropic solve must NOT populate laminate_results
        assert not getattr(solver, "laminate_results", None)

        # Analytical root bending stress: M = |P| * L, c = H/2
        M_root = abs(P) * L
        sigma_b_exact = M_root * (200.0 / 2.0) / sec.Iy
        assert np.isclose(np.max(np.abs(stresses["bending"])), sigma_b_exact, rtol=1e-2)

        # Analytical neutral-axis web shear stress: tau = |V| * Q_max / (Iy * tw)
        bf, d, tw, tf = 100.0, 200.0, 8.0, 12.0
        Q_max = bf * tf * (d / 2.0 - tf / 2.0) + tw * (d / 2.0 - tf) * ((d / 2.0 - tf) / 2.0)
        tau_exact = abs(P) * Q_max / (sec.Iy * tw)
        assert np.isclose(np.max(np.abs(stresses["shear"])), tau_exact, rtol=1e-2)

        # Principal stresses must be populated and satisfy Mohr's circle (sigma_y = 0)
        assert np.max(np.abs(stresses["sigma_1"])) > 0.0
        assert np.max(np.abs(stresses["sigma_2"])) > 0.0
        mask = stresses["mask"]
        sx = stresses["axial"][0, mask] + stresses["bending"][0, mask]
        txy = stresses["shear"][0, mask]
        s1_exp = 0.5 * sx + np.sqrt((0.5 * sx) ** 2 + txy**2)
        s2_exp = 0.5 * sx - np.sqrt((0.5 * sx) ** 2 + txy**2)
        np.testing.assert_allclose(stresses["sigma_1"][0, mask], s1_exp, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(stresses["sigma_2"][0, mask], s2_exp, rtol=1e-9, atol=1e-9)

        # get_peak_summary must use isotropic criteria (Von Mises by default, Tresca, Max Principal)
        summary_vm = ResultsEngine.get_peak_summary(solver)
        assert np.isclose(summary_vm["sf"], 250.0 / summary_vm["max_von_mises"], rtol=1e-6)
        assert np.isclose(summary_vm["mos"], summary_vm["sf"] - 1.0, rtol=1e-9)

        summary_tresca = ResultsEngine.get_peak_summary(solver, failure_criterion="tresca")
        assert summary_tresca["sf"] <= summary_vm["sf"] + 1e-9

        summary_mp = ResultsEngine.get_peak_summary(solver, failure_criterion="max_principal")
        assert np.isclose(summary_mp["sf"], 400.0 / np.max(np.abs(stresses["sigma_1"])), rtol=1e-2)

    def test_tbeam_asymmetric_bending_stresses(self):
        L = 1000.0
        P = -4000.0  # hogging at root: top in tension (+), bottom in compression (-)
        mesh = Mesh.from_path([(0.0, 0.0), (L, 0.0)], elements_per_segment=10)
        mat = get_material("steel_a36")
        sec = TBeamSection(flange_width=100.0, flange_thickness=15.0, web_height=135.0, web_thickness=10.0).properties()

        solver = BeamSolver(mesh, mat, sec)
        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("TBeamTip")
        lc.point_load(node=10, fy=P)
        solver.solve_static(lc, bc)

        stresses = solver.calculate_stresses(num_x_points=11, num_y_points=31, num_z_points=21)
        M_root = solver.calculate_internal_forces(num_points=11)["bending_moments"][0]

        root_b = stresses["bending"][0]
        expected_top = -M_root * sec.y_top / sec.Iy
        expected_bot = -M_root * sec.y_bottom / sec.Iy

        # Verify distinct top and bottom extreme fiber magnitudes
        assert abs(expected_bot) > 2.0 * abs(expected_top)
        assert np.isclose(np.max(root_b), expected_top, rtol=1e-2)
        assert np.isclose(np.min(root_b), expected_bot, rtol=1e-2)


class TestCompositePhysics:
    def test_narrow_asymmetric_laminate_stiffness_exact_inverse(self):
        ply = Ply(E1=150000.0, E2=10000.0, nu12=0.3, G12=5000.0, thickness=1.0)
        lam = Laminate("AsymNarrow", beam_type="narrow", stack=[(ply, 0), (ply, 90)])
        width = 20.0
        sec = rectangular(width=width, height=lam.total_thickness)

        stiff = lam.get_sectional_stiffness(sec)
        ABD_inv = np.linalg.inv(lam.ABD)
        sub_comp = np.array([
            [ABD_inv[0, 0], ABD_inv[0, 3]],
            [ABD_inv[3, 0], ABD_inv[3, 3]],
        ])
        sub_stiff = np.array([
            [stiff["EA"], stiff["ES"]],
            [stiff["ES"], stiff["EI"]],
        ])
        np.testing.assert_allclose(sub_stiff @ sub_comp, width * np.eye(2), rtol=1e-10, atol=1e-10)

        # Cantilever tip axial displacement under pure tip moment M: u(L) = b11 * (M / width) * L
        L = 1000.0
        M_tip = 5000.0
        mesh = Mesh.from_path([(0.0, 0.0), (L, 0.0)], elements_per_segment=10)
        solver = BeamSolver(mesh, lam, sec)
        bc = BoundaryConditionSet()
        bc.fixed_support(0)
        lc = LoadCase("TipMoment")
        lc.moment(node=10, mz=M_tip)
        displ = solver.solve_static(lc, bc)

        tip_u = displ[3 * 10]
        # Verify exact analytical coupling relation u(L) = b11 * (M/width) * L
        expected_u_mag = abs(ABD_inv[0, 3] * (M_tip / width) * L)
        assert abs(tip_u) == pytest.approx(expected_u_mag, rel=1e-4)

    def test_sandwich_rotatory_inertia_exact(self):
        # High-density stiff skins, very low-density soft core
        skin = Ply(E1=70000.0, E2=70000.0, nu12=0.3, G12=27000.0, thickness=1.0, rho=2.7e-9)
        core = Ply(E1=100.0, E2=100.0, nu12=0.3, G12=40.0, thickness=20.0, rho=0.05e-9)
        lam = Laminate("Sandwich", stack=[(skin, 0), (core, 0), (skin, 0)])
        width = 50.0
        sec = rectangular(width=width, height=lam.total_thickness)

        rho_I = lam.get_rotatory_inertia(sec)

        # Exact manual integral: width * sum(rho_k * (z_top^3 - z_bot^3) / 3)
        z = -lam.total_thickness / 2.0
        exact_rho_I = 0.0
        for p, _ in lam.plies:
            z_next = z + p.thickness
            exact_rho_I += width * p.rho * (z_next**3 - z**3) / 3.0
            z = z_next

        assert rho_I == pytest.approx(exact_rho_I, rel=1e-12)

        # Must differ significantly from uniform-density approximation rho_avg * EI / EA
        stiff = lam.get_sectional_stiffness(sec)
        approx_rho_I = lam.get_linear_density(sec) * stiff["EI"] / stiff["EA"]
        assert abs(rho_I - approx_rho_I) / rho_I > 0.1


class TestCrossSectionTorsionAndAlignment:
    def test_rectangular_torsion_constant(self):
        sq = RectangularSection(width=10.0, height=10.0).properties()
        # Exact St. Venant torsion constant for square: J ≈ 0.1406 * a^4
        assert sq.J == pytest.approx(0.1406 * 10.0**4, rel=5e-3)

        tall = RectangularSection(width=50.0, height=100.0).properties()
        wide = RectangularSection(width=100.0, height=50.0).properties()
        assert tall.J > 0.0
        assert tall.J == pytest.approx(wide.J, rel=1e-12)

    def test_box_torsion_constant_midplane_perimeter(self):
        B, H, t = 80.0, 120.0, 6.0
        props = BoxSection(width=B, height=H, thickness=t).properties()
        Am = (B - t) * (H - t)
        perimeter = 2.0 * ((B - t) + (H - t))
        expected_J = (4.0 * Am**2 * t) / perimeter
        assert props.J == pytest.approx(expected_J, rel=1e-12)

    def test_cchannel_stress_profile_matches_centroid(self):
        sec = CChannelSection(height=160.0, flange_width=80.0, web_thickness=8.0, flange_thickness=12.0)
        props = sec.properties()
        # Evaluate web region on a fine line at y=0
        z = np.linspace(props.z_left - 2.0, props.z_right + 2.0, 401)
        y = np.zeros_like(z)
        mask, _, _ = sec.get_stress_profile(y, z)
        z_web = z[mask]
        assert z_web.min() == pytest.approx(props.z_left, abs=0.6)
        assert z_web.max() == pytest.approx(props.z_left + sec.web_thickness, abs=0.6)

    def test_asymmetric_section_warnings(self):
        mesh = Mesh.from_path([(0.0, 0.0), (1000.0, 0.0)], elements_per_segment=4)
        mat = get_material("steel_a36")

        l_sec = LSection(leg_length_vertical=100.0, leg_length_horizontal=100.0, thickness=10.0).properties()
        with pytest.warns(UserWarning, match="asymmetric"):
            BeamSolver(mesh, mat, l_sec)

        c_sec = CChannelSection(height=160.0, flange_width=80.0, web_thickness=8.0, flange_thickness=12.0).properties()
        with pytest.warns(UserWarning, match="offset shear center"):
            BeamSolver(mesh, mat, c_sec)


class TestAngledPointLoadsAndMoments:
    def test_angled_point_load_by_x_equilibrium(self):
        L = 1000.0
        theta = np.radians(45.0)
        p_end = (L * np.cos(theta), L * np.sin(theta))
        mesh = Mesh.from_path([(0.0, 0.0), p_end], elements_per_segment=10)
        solver = BeamSolver(mesh, get_material("steel_a36"), rectangular(50.0, 100.0))
        bc = BoundaryConditionSet()
        bc.fixed_support(0)

        x_load = 0.5 * L * np.cos(theta)
        fy = -1000.0
        lc = LoadCase("AngledPoint")
        lc.point_load(x=x_load, fy=fy)
        solver.solve_static(lc, bc)

        eq = solver.verify_equilibrium()
        assert abs(eq["residual_fx"]) < 1e-4
        assert abs(eq["residual_fy"]) < 1e-4
        assert abs(eq["residual_mz"]) < 1e-3

        assert np.isclose(solver.reactions[0], 0.0, atol=1e-4)
        assert np.isclose(solver.reactions[1], -fy, rtol=1e-5)
        assert np.isclose(solver.reactions[2], -fy * x_load, rtol=1e-4)

    def test_angled_concentrated_moment_by_x_equilibrium(self):
        L = 1000.0
        theta = np.radians(45.0)
        p_end = (L * np.cos(theta), L * np.sin(theta))
        mesh = Mesh.from_path([(0.0, 0.0), p_end], elements_per_segment=10)
        solver = BeamSolver(mesh, get_material("steel_a36"), rectangular(50.0, 100.0))
        bc = BoundaryConditionSet()
        bc.fixed_support(0)

        x_load = 0.5 * L * np.cos(theta)
        mz = 5000.0
        lc = LoadCase("AngledMoment")
        lc.moment(x=x_load, mz=mz)
        solver.solve_static(lc, bc)

        eq = solver.verify_equilibrium()
        assert abs(eq["residual_fx"]) < 1e-4
        assert abs(eq["residual_fy"]) < 1e-4
        assert abs(eq["residual_mz"]) < 1e-3

        assert np.isclose(solver.reactions[0], 0.0, atol=1e-4)
        assert np.isclose(solver.reactions[1], 0.0, atol=1e-4)
        assert np.isclose(solver.reactions[2], -mz, rtol=1e-5)
