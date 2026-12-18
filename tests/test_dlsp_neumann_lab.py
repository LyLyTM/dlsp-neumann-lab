import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dlsp_neumann_lab.core import (  # noqa: E402
    adjoint_exact,
    adjoint_exact_timevarying,
    adjoint_neumann,
    adjoint_neumann_timevarying,
    cosine,
    diagonal,
    forward,
    geometric_bound,
    invert_speedup,
    jordan,
    make_gs,
    norm,
    operator_norm,
    picard,
    picard_iters_to_tol,
    picard_speedup,
    ppl_reduction_to_nats,
    random_matrix,
    rel_error,
    rotation_blocks,
    shear,
    state_benefit,
    sub,
    scalar_fixed_point,
)


class TestJacobians(unittest.TestCase):
    def test_rotation_norm_is_rho(self):
        for rho in (0.0, 0.5, 0.9, 0.99):
            self.assertAlmostEqual(operator_norm(rotation_blocks(8, rho)), rho, places=6)

    def test_diagonal_norm_is_rho(self):
        self.assertAlmostEqual(operator_norm(diagonal(8, 0.9)), 0.9, places=6)

    def test_jordan_norm_exceeds_spectral_radius(self):
        J = jordan(8, 0.5, superdiag=1.0)
        self.assertGreater(operator_norm(J), 1.0)  # rho=0.5 but norm > 1

    def test_random_matrix_norm_is_rho(self):
        rng = random.Random(1)
        self.assertAlmostEqual(operator_norm(random_matrix(6, 0.8, rng)), 0.8, places=4)


class TestAdjoints(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)
        self.T, self.d = 48, 8
        self.gs = make_gs(self.T, self.d, self.rng)

    def test_neumann_full_window_is_exact(self):
        J = rotation_blocks(self.d, 0.95)
        exact = adjoint_exact(J, self.gs)
        approx = adjoint_neumann(J, self.gs, self.T)
        self.assertLess(rel_error(approx, exact), 1e-12)

    def test_neumann_w1_is_stateless(self):
        J = rotation_blocks(self.d, 0.95)
        approx = adjoint_neumann(J, self.gs, 1)
        for a, g in zip(approx, self.gs):
            self.assertEqual(a, g)

    def test_zero_jacobian_exact_at_w1(self):
        J = rotation_blocks(self.d, 0.0)
        exact = adjoint_exact(J, self.gs)
        self.assertLess(rel_error(adjoint_neumann(J, self.gs, 1), exact), 1e-12)

    def test_error_decreases_in_W(self):
        J = rotation_blocks(self.d, 0.9)
        exact = adjoint_exact(J, self.gs)
        errs = [rel_error(adjoint_neumann(J, self.gs, W), exact) for W in (1, 2, 4, 8, 16)]
        self.assertEqual(errs, sorted(errs, reverse=True))

    def test_error_increases_in_rho(self):
        errs = []
        for rho in (0.3, 0.6, 0.9, 0.99):
            J = rotation_blocks(self.d, rho)
            errs.append(rel_error(adjoint_neumann(J, self.gs, 4), adjoint_exact(J, self.gs)))
        self.assertEqual(errs, sorted(errs))

    def test_aligned_gs_worse_than_random(self):
        J = rotation_blocks(self.d, 0.9, angle=0.0)  # J = rho*I: tails add
        exact_r = adjoint_exact(J, self.gs)
        gs_a = make_gs(self.T, self.d, random.Random(3), mode="aligned")
        def abs_tail(gs, exact):
            approx = adjoint_neumann(J, gs, 4)
            return max(norm(sub(a, e)) for a, e in zip(approx, exact)) / max(
                norm(g) for g in gs)
        self.assertGreater(abs_tail(gs_a, adjoint_exact(J, gs_a)),
                           abs_tail(self.gs, exact_r))

    def test_geometric_bound_holds_for_normal(self):
        # Per-token absolute tail <= rho^W/(1-rho) * max||g|| when ||J||=rho.
        rho, W = 0.8, 4
        J = rotation_blocks(self.d, rho)
        exact = adjoint_exact(J, self.gs)
        approx = adjoint_neumann(J, self.gs, W)
        gmax = max(norm(g) for g in self.gs)
        for a, e in zip(approx, exact):
            self.assertLessEqual(norm(sub(a, e)), geometric_bound(rho, W) * gmax + 1e-9)

    def test_jordan_breaks_rho_bound(self):
        # Spectral radius 0.5 predicts a tiny tail; non-normality breaks it.
        J = jordan(self.d, 0.5, superdiag=1.0)
        exact = adjoint_exact(J, self.gs)
        approx = adjoint_neumann(J, self.gs, 4)
        gmax = max(norm(g) for g in self.gs)
        worst = max(norm(sub(a, e)) for a, e in zip(approx, exact))
        self.assertGreater(worst, geometric_bound(0.5, 4) * gmax)

    def test_timevarying_full_window_exact(self):
        rng = random.Random(7)
        Js = [rotation_blocks(self.d, rng.uniform(0.5, 0.98), angle=rng.uniform(0, 3))
              for _ in range(self.T + 1)]
        exact = adjoint_exact_timevarying(Js, self.gs)
        approx = adjoint_neumann_timevarying(Js, self.gs, self.T)
        self.assertLess(rel_error(approx, exact), 1e-10)

    def test_cosine_near_one_for_small_rho(self):
        J = rotation_blocks(self.d, 0.3)
        exact = adjoint_exact(J, self.gs)
        self.assertGreater(cosine(adjoint_neumann(J, self.gs, 4), exact), 0.999)


class TestPicard(unittest.TestCase):
    def test_picard_exact_after_T_iters(self):
        rng = random.Random(5)
        T, d = 24, 6
        J = rotation_blocks(d, 0.99)
        us = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
        exact = forward(J, us)
        approx = picard(J, us, T)
        for a, e in zip(approx, exact):
            self.assertLess(norm(sub(a, e)), 1e-9)

    def test_picard_iters_increase_in_rho(self):
        rng = random.Random(5)
        T, d = 256, 6
        us = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
        it_lo, _ = picard_iters_to_tol(rotation_blocks(d, 0.5), us, tol=1e-6)
        it_hi, _ = picard_iters_to_tol(rotation_blocks(d, 0.99), us, tol=1e-6)
        self.assertLess(it_lo, it_hi)
        self.assertLessEqual(it_hi, T)


class TestTrainingAndBenefit(unittest.TestCase):
    def test_noiseless_all_W_share_optimum(self):
        for W in (1, 2, 4, 128):
            rho_w, loss_w, rho_exact, _ = scalar_fixed_point(0.9, W=W, noise=0.0)
            self.assertAlmostEqual(rho_w, 0.9, delta=0.01)
            self.assertAlmostEqual(loss_w, 0.0, delta=1e-9)

    def test_noisy_truncation_moves_fixed_point(self):
        rho_w1, loss_w1, rho_exact, loss_min = scalar_fixed_point(0.9, W=1, noise=1.0)
        rho_w4, loss_w4, _, _ = scalar_fixed_point(0.9, W=4, noise=1.0)
        self.assertGreater(abs(rho_w1 - rho_exact), abs(rho_w4 - rho_exact))
        self.assertGreater(loss_w1, loss_w4)
        self.assertGreaterEqual(loss_w4, loss_min)

    def test_state_benefit_ratio(self):
        mse_stateless, mse_state = state_benefit(0.9, T=20000, seed=1)
        # Theory: Var(x)=1/(1-rho^2)=5.26, innovation var=1.
        self.assertAlmostEqual(mse_stateless, 1 / (1 - 0.81), delta=0.6)
        self.assertAlmostEqual(mse_state, 1.0, delta=0.15)


class TestInversions(unittest.TestCase):
    def test_amdahl(self):
        self.assertAlmostEqual(invert_speedup(2.0), 0.5)
        self.assertAlmostEqual(invert_speedup(20.0), 0.95)

    def test_picard_speedup_model(self):
        self.assertAlmostEqual(picard_speedup(1024, 16, 1024), 64.0)
        self.assertLess(picard_speedup(1024, 200, 64), 1.0)

    def test_ppl_nats(self):
        self.assertAlmostEqual(ppl_reduction_to_nats(10.5), 0.111, delta=0.002)
        self.assertAlmostEqual(ppl_reduction_to_nats(12.4), 0.132, delta=0.002)
        self.assertTrue(math.isfinite(ppl_reduction_to_nats(50)))


if __name__ == "__main__":
    unittest.main()
