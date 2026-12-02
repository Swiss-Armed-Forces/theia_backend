import math
import random
import unittest

from theia.guidance import (
    closest_approach,
    fly_arc,
    intercept_time,
    line_of_sight_rate,
    proportional_navigation,
)


def _vec(v) -> tuple[float, float, float]:
    x, y, z = v
    return (float(x), float(y), float(z))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _scale(s, a):
    return tuple(s * x for x in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a):
    return math.sqrt(_dot(a, a))


def _random_vector(rng: random.Random, scale: float):
    return tuple(rng.uniform(-scale, scale) for _ in range(3))


class VectorTestCase(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected, places=6):
        actual = _vec(actual)
        expected = _vec(expected)
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            self.assertAlmostEqual(
                a, e, places=places, msg=f"component {i}: {actual} != {expected}"
            )

    def assertFiniteVector(self, v):
        for component in _vec(v):
            self.assertTrue(math.isfinite(component), msg=f"{v} is not finite")


class TestLineOfSightRate(VectorTestCase):
    def test_crossing_target(self):
        omega = line_of_sight_rate((1000.0, 0.0, 0.0), (0.0, 100.0, 0.0))

        self.assertVectorAlmostEqual(omega, (0.0, 0.0, 0.1))

    def test_out_of_plane_motion(self):
        # r x v = (4*5, -3*5, 0) = (20, -15, 0); |r|^2 = 25.
        omega = line_of_sight_rate((3.0, 4.0, 0.0), (0.0, 0.0, 5.0))

        self.assertVectorAlmostEqual(omega, (0.8, -0.6, 0.0))

    def test_head_on_closing_has_no_rotation(self):
        omega = line_of_sight_rate((1000.0, 0.0, 0.0), (-200.0, 0.0, 0.0))

        self.assertVectorAlmostEqual(omega, (0.0, 0.0, 0.0))

    def test_scaling(self):
        r = (1000.0, 200.0, -300.0)
        v = (10.0, 100.0, 20.0)
        omega = _vec(line_of_sight_rate(r, v))

        self.assertVectorAlmostEqual(
            line_of_sight_rate(_scale(2.0, r), v), _scale(0.5, omega), places=9
        )
        self.assertVectorAlmostEqual(
            line_of_sight_rate(r, _scale(2.0, v)), _scale(2.0, omega), places=9
        )

    def test_perpendicular_to_relative_position_and_velocity(self):
        rng = random.Random(1)
        for _ in range(10):
            r = _random_vector(rng, 10_000.0)
            v = _random_vector(rng, 500.0)
            omega = _vec(line_of_sight_rate(r, v))
            tolerance = 1e-9 * _norm(omega) * max(_norm(r), _norm(v))

            self.assertLessEqual(abs(_dot(omega, r)), tolerance)
            self.assertLessEqual(abs(_dot(omega, v)), tolerance)

    def test_zero_relative_position_gives_zero(self):
        omega = line_of_sight_rate((0.0, 0.0, 0.0), (100.0, 0.0, 0.0))

        self.assertFiniteVector(omega)
        self.assertVectorAlmostEqual(omega, (0.0, 0.0, 0.0))


class TestProportionalNavigation(VectorTestCase):
    def test_worked_example(self):
        # omega = (0, 0, 0.1); omega x V_M = (0, 30, 0); a = 3 * (0, 30, 0).
        a = proportional_navigation(
            (1000.0, 0.0, 0.0), (0.0, 100.0, 0.0), (300.0, 0.0, 0.0), 3.0
        )

        self.assertVectorAlmostEqual(a, (0.0, 90.0, 0.0))

    def test_turns_towards_the_side_the_target_drifts_to(self):
        a = proportional_navigation(
            (1000.0, 0.0, 0.0), (0.0, -100.0, 0.0), (300.0, 0.0, 0.0), 3.0
        )

        self.assertVectorAlmostEqual(a, (0.0, -90.0, 0.0))

    def test_collision_course_needs_no_acceleration(self):
        # Constant bearing: relative velocity parallel to the line of sight.
        a = proportional_navigation(
            (1000.0, -1000.0, 0.0), (-100.0, 100.0, 0.0), (100.0, 0.0, 0.0), 4.0
        )

        self.assertVectorAlmostEqual(a, (0.0, 0.0, 0.0))

    def test_acceleration_is_perpendicular_to_missile_velocity(self):
        rng = random.Random(2)
        for _ in range(10):
            r = _random_vector(rng, 10_000.0)
            v = _random_vector(rng, 500.0)
            vm = _random_vector(rng, 1000.0)
            a = _vec(proportional_navigation(r, v, vm, 4.0))

            self.assertLessEqual(abs(_dot(a, vm)), 1e-9 * _norm(a) * _norm(vm))

    def test_magnitude_is_gain_times_omega_cross_missile_velocity(self):
        rng = random.Random(3)
        for _ in range(10):
            r = _random_vector(rng, 10_000.0)
            v = _random_vector(rng, 500.0)
            vm = _random_vector(rng, 1000.0)
            gain = rng.uniform(2.0, 5.0)
            omega = _vec(line_of_sight_rate(r, v))
            expected = gain * _norm(_cross(omega, vm))

            a = _vec(proportional_navigation(r, v, vm, gain))

            self.assertAlmostEqual(_norm(a), expected, delta=1e-9 * expected)

    def test_linear_in_gain(self):
        r = (1000.0, 200.0, -300.0)
        v = (10.0, 100.0, 20.0)
        vm = (300.0, 50.0, 0.0)
        a1 = _vec(proportional_navigation(r, v, vm, 1.0))

        self.assertVectorAlmostEqual(
            proportional_navigation(r, v, vm, 4.0), _scale(4.0, a1), places=9
        )
        self.assertVectorAlmostEqual(
            proportional_navigation(r, v, vm, 0.0), (0.0, 0.0, 0.0)
        )

    def test_rotation_axis_parallel_to_missile_velocity_gives_zero(self):
        # omega = (0, 0, -0.1) is parallel to V_M = (0, 0, 300).
        a = proportional_navigation(
            (0.0, 1000.0, 0.0), (100.0, 0.0, 0.0), (0.0, 0.0, 300.0), 4.0
        )

        self.assertFiniteVector(a)
        self.assertVectorAlmostEqual(a, (0.0, 0.0, 0.0))

    def test_zero_relative_position_gives_zero(self):
        a = proportional_navigation(
            (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (300.0, 0.0, 0.0), 4.0
        )

        self.assertFiniteVector(a)
        self.assertVectorAlmostEqual(a, (0.0, 0.0, 0.0))


class TestInterceptTime(unittest.TestCase):
    """
    ``intercept_time(r_rel, v_target, speed)``: earliest t >= 0 with
    |r_rel + v_target t| = speed t, i. e. when a missile flying straight at
    ``speed`` can meet a target moving with constant velocity; None if no
    such t exists.
    """

    def test_stationary_target(self):
        self.assertAlmostEqual(
            intercept_time((3000.0, 4000.0, 0.0), (0.0, 0.0, 0.0), 100.0), 50.0
        )

    def test_crossing_target(self):
        # 8000^2 + (600 t)^2 = (1000 t)^2  =>  t = 10.
        self.assertAlmostEqual(
            intercept_time((8000.0, 0.0, 0.0), (0.0, 600.0, 0.0), 1000.0), 10.0
        )

    def test_target_as_fast_as_missile(self):
        # Quadratic term vanishes: 1000^2 + (-1000 + 100 t)^2 = (100 t)^2
        # => 2e6 - 2e5 t = 0  =>  t = 10.
        self.assertAlmostEqual(
            intercept_time((1000.0, -1000.0, 0.0), (0.0, 100.0, 0.0), 100.0), 10.0
        )

    def test_earliest_of_two_solutions(self):
        # Target 1000 m ahead, approaching head-on at 2000 m/s; missile
        # 300 m/s. Two times satisfy |r + v t| = 300 t:
        # - t = 1000 / 2300 s ~ 0.435 s: missile flies towards the target,
        #   closing at 2000 + 300 m/s; they meet at x ~ 130 m.
        # - t = 1000 / 1700 s ~ 0.588 s: missile flies away (-x) and the
        #   target, having passed the origin, overtakes it from behind at
        #   2000 - 300 m/s; they meet at x ~ -176 m.
        # In a t^2 + b t + c = 0 (a = 3.91e6, b = -4e6, c = 1e6) both roots
        # are positive; the earliest is the intercept wanted. This is the
        # only test with two positive roots (a faster missile, a < 0, always
        # has exactly one), so it catches an implementation that takes the
        # later root, e.g. the "+" root (-b + sqrt(D)) / 2a = 0.588 s or the
        # maximum of the positive roots.
        self.assertAlmostEqual(
            intercept_time((1000.0, 0.0, 0.0), (-2000.0, 0.0, 0.0), 300.0),
            1000.0 / 2300.0,
        )

    def test_solution_satisfies_the_intercept_condition(self):
        rng = random.Random(5)
        for _ in range(10):
            r = _random_vector(rng, 10_000.0)
            v = _random_vector(rng, 150.0)  # |v| <= 260 m/s
            speed = rng.uniform(300.0, 1200.0)  # always faster than the target

            t = intercept_time(r, v, speed)

            self.assertIsNotNone(t)
            self.assertGreater(t, 0.0)
            self.assertAlmostEqual(
                _norm(_add(r, _scale(t, v))), speed * t, delta=1e-9 * speed * t
            )

    def test_faster_receding_target_cannot_be_intercepted(self):
        self.assertIsNone(intercept_time((1000.0, 0.0, 0.0), (200.0, 0.0, 0.0), 100.0))

    def test_equally_fast_receding_target_cannot_be_intercepted(self):
        self.assertIsNone(intercept_time((1000.0, 0.0, 0.0), (100.0, 0.0, 0.0), 100.0))

    def test_faster_target_passing_too_far_away_cannot_be_intercepted(self):
        # Target at (1000, -5000, 0) moving +y at 2000 m/s: closest approach
        # 1000 m at t = 2.5 s. The missile (300 m/s) reaches at most 300 t, so
        # the target is always out of reach (e.g. at t = 2.5 s: 1000 m vs.
        # 750 m). In a t^2 + b t + c = 0 (a = |v|^2 - V^2 = 3.91e6,
        # b = 2 r.v = -2e7, c = |r|^2 = 2.6e7) the discriminant
        # b^2 - 4ac = 4e14 - 4.066e14 is negative: no real root. Only ~1.6 %
        # below zero, so a sloppy tolerance would wrongly find an intercept.
        #
        # The three "cannot be intercepted" tests cover different branches:
        # here no real root; faster receding target: both roots negative;
        # equally fast receding target: a = 0 (linear), negative root.
        self.assertIsNone(
            intercept_time((1000.0, -5000.0, 0.0), (0.0, 2000.0, 0.0), 300.0)
        )

    def test_target_at_missile_position(self):
        self.assertEqual(intercept_time((0.0, 0.0, 0.0), (100.0, 0.0, 0.0), 300.0), 0.0)


class TestClosestApproach(VectorTestCase):
    """
    ``closest_approach(missile_offset, relative_velocity, duration)
    -> (t_closest, miss_vector)``.

    Variables
    ---------
    missile_offset
        Position of the missile relative to the target at the start of the
        interval, i.e. missile minus target [m]. (Note: the opposite sign of
        ``r_rel`` in the other guidance functions, which is target minus
        missile.)
    relative_velocity
        Velocity of the missile relative to the target, i.e. missile minus
        target velocity [m/s]. Constant over the interval, so the offset
        changes linearly: offset(t) = missile_offset + relative_velocity * t.
    duration
        Length of the interval [s]; in the homing system one guidance
        sub-step (``guidance_period``, e.g. 0.05 s).
    t_closest
        Time within [0, duration] at which the distance |offset(t)| is
        smallest [s]. Closed form:
        clamp(-missile_offset . relative_velocity / |relative_velocity|^2,
        0, duration).
    miss_vector
        offset(t_closest), the missile's position relative to the target at
        the closest approach [m]. Its length is the miss distance.

    The homing system applies it per guidance sub-step to catch a pass
    within the kill radius *between* sample points: at 2300 m/s closing
    speed the two move 115 m relative to each other per 0.05 s sub-step.
    """

    def test_pass_within_interval(self):
        # Flies past the target 5 m abeam: closest at t = 100 / 200.
        t_closest, miss_vector = closest_approach(
            (-100.0, 5.0, 0.0), (200.0, 0.0, 0.0), 1.0
        )

        self.assertAlmostEqual(t_closest, 0.5)
        self.assertVectorAlmostEqual(miss_vector, (0.0, 5.0, 0.0))

    def test_direct_hit(self):
        t_closest, miss_vector = closest_approach(
            (-100.0, 0.0, 0.0), (200.0, 0.0, 0.0), 1.0
        )

        self.assertAlmostEqual(t_closest, 0.5)
        self.assertVectorAlmostEqual(miss_vector, (0.0, 0.0, 0.0))

    def test_receding_is_closest_at_start(self):
        # Unclamped t_closest would be negative (the pass lies in the past).
        t_closest, miss_vector = closest_approach(
            (100.0, 5.0, 0.0), (50.0, 0.0, 0.0), 1.0
        )

        self.assertEqual(t_closest, 0.0)
        self.assertVectorAlmostEqual(miss_vector, (100.0, 5.0, 0.0))

    def test_still_approaching_is_closest_at_end(self):
        # Unclamped t_closest = 5 would lie beyond the interval.
        t_closest, miss_vector = closest_approach(
            (-1000.0, 5.0, 0.0), (200.0, 0.0, 0.0), 1.0
        )

        self.assertEqual(t_closest, 1.0)
        self.assertVectorAlmostEqual(miss_vector, (-800.0, 5.0, 0.0))

    def test_no_relative_motion(self):
        t_closest, miss_vector = closest_approach((3.0, 4.0, 0.0), (0.0, 0.0, 0.0), 1.0)

        self.assertEqual(t_closest, 0.0)
        self.assertVectorAlmostEqual(miss_vector, (3.0, 4.0, 0.0))

    def test_is_the_minimum_over_the_interval(self):
        # Against brute-force sampling, for random geometries: no sampled
        # distance may be smaller than the miss distance.
        rng = random.Random(6)
        for _ in range(10):
            missile_offset = _random_vector(rng, 1000.0)
            relative_velocity = _random_vector(rng, 2000.0)
            duration = rng.uniform(0.01, 1.0)

            t_closest, miss_vector = closest_approach(
                missile_offset, relative_velocity, duration
            )

            self.assertGreaterEqual(t_closest, 0.0)
            self.assertLessEqual(t_closest, duration)
            self.assertVectorAlmostEqual(
                miss_vector,
                _add(missile_offset, _scale(t_closest, relative_velocity)),
            )
            for k in range(101):
                t_sample = duration * (k / 100)
                sample_distance = _norm(
                    _add(missile_offset, _scale(t_sample, relative_velocity))
                )
                self.assertLessEqual(_norm(_vec(miss_vector)), sample_distance)


class TestFlyArc(VectorTestCase):
    def test_zero_acceleration_flies_straight(self):
        p, v = fly_arc((1.0, 2.0, 3.0), (100.0, -50.0, 10.0), (0.0, 0.0, 0.0), 2.0)

        self.assertVectorAlmostEqual(p, (201.0, -98.0, 23.0))
        self.assertVectorAlmostEqual(v, (100.0, -50.0, 10.0))

    def test_quarter_circle(self):
        # Turn rate a / V = pi / 2 rad/s, radius V / (a / V) = 200 / pi.
        p, v = fly_arc(
            (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (0.0, 50.0 * math.pi, 0.0), 1.0
        )

        self.assertVectorAlmostEqual(p, (200.0 / math.pi, 200.0 / math.pi, 0.0))
        self.assertVectorAlmostEqual(v, (0.0, 100.0, 0.0))

    def test_speed_is_conserved(self):
        rng = random.Random(4)
        for _ in range(10):
            v = _random_vector(rng, 1000.0)
            # Random acceleration, made perpendicular to v.
            raw = _random_vector(rng, 300.0)
            a = _sub(raw, _scale(_dot(raw, v) / _dot(v, v), v))
            h = rng.uniform(0.01, 2.0)

            _, v_new = fly_arc((0.0, 0.0, 0.0), v, a, h)

            self.assertAlmostEqual(_norm(_vec(v_new)), _norm(v), places=6)

    def test_chord_length_of_arc(self):
        # Turn rate 2/3 rad/s, radius 450 m: chord = 2 R sin(theta / 2) < arc = 300 m.
        p, _ = fly_arc((0.0, 0.0, 0.0), (300.0, 0.0, 0.0), (0.0, 0.0, 200.0), 1.0)

        self.assertAlmostEqual(_norm(_vec(p)), 900.0 * math.sin(1.0 / 3.0), places=6)

    def test_tiny_acceleration_is_continuous_with_straight_flight(self):
        p, v = fly_arc((0.0, 0.0, 0.0), (300.0, 0.0, 0.0), (0.0, 1e-12, 0.0), 1.0)

        self.assertFiniteVector(p)
        self.assertFiniteVector(v)
        self.assertVectorAlmostEqual(p, (300.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(v, (300.0, 0.0, 0.0))

    def test_two_half_arcs_equal_one_arc(self):
        # fly_arc must be exact: one arc of h equals two consecutive arcs of
        # h / 2 of the same turn. An approximate integrator (Euler, Euler with
        # speed renormalisation, midpoint) has a step-size dependent error and
        # fails; the general 3D vectors also catch frame/sign errors. The turn
        # rate is |a0| / |v0| ~ 0.29 rad/s, i.e. ~34 deg over h = 2 s.
        #
        # "Same turn" means the acceleration is fixed relative to the missile:
        # constant magnitude, perpendicular to the current velocity, in a fixed
        # plane. After the first half the velocity has rotated, so a0 is no
        # longer perpendicular to it. The second half's acceleration is
        # therefore rebuilt: normal x v_half lies in the turn plane,
        # perpendicular to v_half, on the same side as a0; scaled to |a0|.
        #
        # This exactness is what lets the homing system split a step into
        # guidance sub-steps without integration error.
        p0 = (10.0, 20.0, 30.0)
        v0 = (200.0, 100.0, -50.0)
        # Perpendicular to v0: (200*1 + 100*(-2) + (-50)*0 = 0).
        a0 = (30.0, -60.0, 0.0)
        h = 2.0

        p_full, v_full = fly_arc(p0, v0, a0, h)

        p_half, v_half = fly_arc(p0, v0, a0, h / 2)
        # Same magnitude, perpendicular to the new velocity, same turn plane.
        normal = _cross(v0, a0)
        turn = _cross(normal, _vec(v_half))
        a_half = _scale(_norm(a0) / _norm(turn), turn)
        p_two, v_two = fly_arc(p_half, v_half, a_half, h / 2)

        self.assertVectorAlmostEqual(p_two, p_full, places=6)
        self.assertVectorAlmostEqual(v_two, v_full, places=6)

    def test_motion_stays_in_the_turn_plane(self):
        p0 = (10.0, 20.0, 30.0)
        v0 = (200.0, 100.0, -50.0)
        a0 = (30.0, -60.0, 0.0)
        normal = _cross(v0, a0)
        unit_normal = _scale(1.0 / _norm(normal), normal)

        p, v = fly_arc(p0, v0, a0, 3.0)

        self.assertAlmostEqual(_dot(_sub(_vec(p), p0), unit_normal), 0.0, places=6)
        self.assertAlmostEqual(_dot(_vec(v), unit_normal), 0.0, places=6)

    def test_position_is_relative_to_start(self):
        p_origin, _ = fly_arc((0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (0.0, 20.0, 0.0), 1.0)
        p_shifted, _ = fly_arc(
            (5.0, 6.0, 7.0), (100.0, 0.0, 0.0), (0.0, 20.0, 0.0), 1.0
        )

        self.assertVectorAlmostEqual(p_shifted, _add(_vec(p_origin), (5.0, 6.0, 7.0)))


if __name__ == "__main__":
    unittest.main()
