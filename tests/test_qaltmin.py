import unittest
from fractions import Fraction as F

from qaltmin.core import (
    ForcedQuadratic, L1Objective, Objective, am_run, am_run_generic,
    am_run_workspace, am_schedule, gates_independent, gates_shared,
    global_optimum_symmetric, is_dyadic, marginal_objective_cost,
    min_bits_exact, quantize, quantized_cycle, run_with_slots,
)


def obj(beta=F(1, 4), r=F(2), alpha=F(1), gamma=None):
    return Objective(alpha, beta, beta if gamma is None else gamma, r)


class TestConditionalUpdates(unittest.TestCase):
    def test_cond_u_is_exact_minimiser_on_grid(self):
        o = obj()
        for v in [F(-2), F(-1, 2), F(0), F(1, 3), F(3)]:
            u_star = o.cond_u(v)
            for k in range(-40, 41):
                u = F(k, 8)
                self.assertLessEqual(o.value(u_star, v), o.value(u, v))

    def test_cond_v_is_exact_minimiser_on_grid(self):
        o = obj(gamma=F(1, 2))
        for u in [F(-3), F(-1, 4), F(1), F(5, 2)]:
            v_star = o.cond_v(u)
            for k in range(-40, 41):
                self.assertLessEqual(o.value(u, v_star), o.value(u, F(k, 8)))

    def test_am_objective_monotone_nonincreasing(self):
        o = obj()
        traj = am_run(o, F(3), F(-1), 7)
        vals = [o.value(u, v) for u, v in traj]
        for a, b in zip(vals, vals[1:]):
            self.assertGreaterEqual(a, b)

    def test_am_converges_to_global_optimum_symmetric(self):
        o = obj()
        f_star, p_star = global_optimum_symmetric(o)
        u, v = am_run(o, F(1), F(1), 80, bits=30)[-1]
        self.assertLess(abs(o.value(u, v) - f_star), F(1, 10 ** 12))
        self.assertLess(abs(u * v - p_star), F(1, 10 ** 9))

    def test_zero_is_saddle_fixed_point(self):
        o = obj()
        traj = am_run(o, F(0), F(0), 10)
        self.assertTrue(all(u == 0 and v == 0 for u, v in traj))
        f_star, _ = global_optimum_symmetric(o)
        self.assertGreater(o.value(F(0), F(0)), f_star)

    def test_sign_symmetry(self):
        o = obj()
        a = am_run(o, F(1), F(2), 7)[-1]
        b = am_run(o, F(-1), F(-2), 7)[-1]
        self.assertEqual(a, (-b[0], -b[1]))
        self.assertEqual(o.value(*a), o.value(*b))

    def test_strong_penalty_optimum_is_zero(self):
        o = obj(beta=F(5), r=F(2))
        f_star, p_star = global_optimum_symmetric(o)
        self.assertEqual(p_star, F(0))
        self.assertEqual(f_star, F(4))

    def test_asymmetric_penalty_no_closed_form(self):
        self.assertIsNone(global_optimum_symmetric(obj(gamma=F(1, 2))))


class TestPrecision(unittest.TestCase):
    def test_quantize_rounds_to_grid(self):
        self.assertEqual(quantize(F(1, 3), 2), F(1, 4))
        self.assertEqual(quantize(F(3, 8), 2), F(1, 2))  # half away from 0
        self.assertEqual(quantize(F(-3, 8), 2), F(-1, 2))
        self.assertEqual(quantize(F(7, 16), 4), F(7, 16))

    def test_min_bits_exact_dyadic(self):
        self.assertEqual(min_bits_exact(F(3, 8)), 3)
        self.assertEqual(min_bits_exact(F(5)), 0)
        self.assertEqual(min_bits_exact(F(1, 512)), 9)

    def test_odd_denominator_never_exact(self):
        for x in [F(1, 3), F(2, 5), F(7, 12), F(1, 10)]:
            self.assertFalse(is_dyadic(x))
            self.assertIsNone(min_bits_exact(x))
            for b in range(0, 25):
                self.assertNotEqual(quantize(x, b), x)

    def test_quantize_error_bound(self):
        for x in [F(1, 3), F(-7, 5), F(22, 7)]:
            for b in range(0, 12):
                self.assertLessEqual(abs(quantize(x, b) - x), F(1, 2 ** (b + 1)))

    def test_quantized_am_stays_on_grid(self):
        o = obj()
        for u, v in am_run(o, F(1), F(1), 20, bits=4):
            self.assertEqual(quantize(u, 4), u)
            self.assertEqual(quantize(v, 4), v)

    def test_quantized_cycle_terminates(self):
        o = obj()
        cycle, transient = quantized_cycle(o, F(1), F(1), bits=3)
        self.assertGreaterEqual(len(cycle), 1)
        self.assertGreaterEqual(transient, 0)


class TestSharing(unittest.TestCase):
    def test_shared_descriptor_reproduces_independent_runs(self):
        objs = [obj(beta=F(1, 8), r=F(1)), obj(beta=F(1, 2), r=F(-3)),
                obj(beta=F(2), r=F(5, 2))]
        for o in objs:
            via_register = am_schedule(objs, [objs.index(o)] * 7, F(1), F(1))
            self.assertEqual(via_register, am_run(o, F(1), F(1), 7))

    def test_marginal_cost_shared_independent_of_rounds(self):
        costs = {marginal_objective_cost(True, r) for r in (1, 2, 4, 16)}
        self.assertEqual(len(costs), 1)
        self.assertLess(marginal_objective_cost(True, 4),
                        marginal_objective_cost(False, 4))

    def test_sharing_reduction_grows_with_objectives(self):
        reds = []
        for o_count in (2, 4, 8, 16):
            reds.append(1 - F(gates_shared(o_count, 4), gates_independent(o_count, 4)))
        for a, b in zip(reds, reds[1:]):
            self.assertLess(a, b)

    def test_slots_equal_objectives_is_exact(self):
        objs = [obj(beta=F(1, 8), r=F(1)), obj(beta=F(1, 2), r=F(2)),
                obj(beta=F(2), r=F(3))]
        for _, val, opt in run_with_slots(objs, 3, F(1), F(1), 80):
            self.assertLess(abs(val - opt), F(1, 10 ** 9))

    def test_slot_collision_can_hurt(self):
        objs = [obj(beta=F(1, 64), r=F(4)), obj(beta=F(4), r=F(4))]
        results = run_with_slots(objs, 1, F(1), F(1), 80)
        gaps = [val - opt for _, val, opt in results]
        self.assertTrue(any(g > F(1, 10) for g in gaps))


class TestIncompatibleAndWorkspace(unittest.TestCase):
    def test_l1_cond_is_exact_minimiser_on_grid(self):
        o = L1Objective(F(1, 4), F(2))
        for v in [F(-2), F(-1, 2), F(1, 3), F(3)]:
            u_star = o.cond_u(v)
            for k in range(-60, 61):
                self.assertLessEqual(o.value(u_star, v), o.value(F(k, 10), v))

    def test_exact_l1_am_can_stall_at_kink_worse_than_forced(self):
        # Coordinate descent on the L1 objective stalls at the asymmetric
        # kink point (2, 1) with value 5/4, while the forced quadratic
        # template reaches a near-symmetric point with lower true L1 value.
        # Exact conditional updates do not imply a good joint optimum.
        l1 = L1Objective(F(1, 4), F(2))
        exact = am_run_generic(l1, F(1), F(1), 40, bits=24)[-1]
        forced = am_run_generic(ForcedQuadratic(l1), F(1), F(1), 40, bits=24)[-1]
        self.assertEqual(l1.value(*exact), F(5, 4))
        self.assertLess(l1.value(*forced), l1.value(*exact))

    def test_cleanup_reproduces_exact_trajectory(self):
        o = obj()
        traj, residue = am_run_workspace(o, F(1), F(1), 7, cleanup=True)
        self.assertEqual(residue, F(0))
        self.assertEqual(traj, am_run(o, F(1), F(1), 7))

    def test_no_cleanup_residue_accumulates_and_drifts(self):
        o = obj()
        traj, residue = am_run_workspace(o, F(1), F(1), 20, cleanup=False, bits=24)
        self.assertEqual(residue, 20 * F(1, 64))
        self.assertNotEqual(traj[-1], am_run(o, F(1), F(1), 20, bits=24)[-1])


if __name__ == "__main__":
    unittest.main()
