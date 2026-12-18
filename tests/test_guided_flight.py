import math
import unittest
from typing import Any

import pydantic

from theia.guidance_law import AbstractGuidanceLaw, GuidanceInput
from theia.guided_flight import fly_guided, launch_velocity


class NoCommand(AbstractGuidanceLaw):
    """Test double: never commands anything, i.e. straight flight."""

    def acceleration(self, state: GuidanceInput):
        return (0.0, 0.0, 0.0)


class ConstantTurnRate(AbstractGuidanceLaw):
    """
    Test double: turns left (about +z) at a constant rate [rad/s],
    a = rate * (z x v) = rate * (-v_y, v_x, 0). Its command has magnitude
    rate * |v| and is perpendicular to v, so the flight is an exact circle of
    radius |v| / rate, however often the law is evaluated.
    """

    rate: float

    def acceleration(self, state: GuidanceInput):
        vx, vy, _ = state.velocity
        return (-self.rate * vy, self.rate * vx, 0.0)


class Recording(AbstractGuidanceLaw):
    """Test double: records every state it is given, commands nothing."""

    calls: list[Any] = pydantic.Field(default_factory=list)

    def acceleration(self, state: GuidanceInput):
        self.calls.append(state)
        return (0.0, 0.0, 0.0)


class Accelerating(AbstractGuidanceLaw):
    """Test double: commands acceleration along the velocity only."""

    def acceleration(self, state: GuidanceInput):
        return tuple(10.0 * v for v in state.velocity)


def fly(law, dt=1.0, **overrides):
    """Flight of a 100 m/s missile at the origin along +x, far from the target."""
    params = dict(
        position=(0.0, 0.0, 0.0),
        velocity=(100.0, 0.0, 0.0),
        target_position=(1e6, 1e6, 0.0),
        target_velocity=(0.0, 0.0, 0.0),
        dt=dt,
        law=law,
        speed=100.0,
        guidance_period=0.05,
        kill_radius=1.0,
    )
    params.update(overrides)
    return fly_guided(**params)


class VectorAssertions:
    def assertVectorAlmostEqual(self, actual, expected, places=6):
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            self.assertAlmostEqual(
                a, e, places=places, msg=f"component {i}: {actual} != {expected}"
            )


class TestFlyGuidedArc(VectorAssertions, unittest.TestCase):
    # Constant turn rate Omega = pi / 2 rad/s at V = 100 m/s: a circle of
    # radius V / Omega = 200 / pi. After t = 1 s the heading has turned by
    # Omega t = pi / 2 (a quarter circle), so
    #     p = (V / Omega) (sin(Omega t), 1 - cos(Omega t)) = (200/pi, 200/pi, 0),
    #     v = V (cos(Omega t), sin(Omega t))               = (0, 100, 0).
    # Every sub-step is an exact arc and the law returns the same Omega again
    # at the start of the next one, so the result does not depend on the
    # guidance period.

    def test_quarter_circle(self):
        law = ConstantTurnRate(rate=math.pi / 2)

        position, velocity = fly(law)

        self.assertVectorAlmostEqual(position, (200 / math.pi, 200 / math.pi, 0.0))
        self.assertVectorAlmostEqual(velocity, (0.0, 100.0, 0.0))

    def test_result_does_not_depend_on_the_guidance_period(self):
        law = ConstantTurnRate(rate=math.pi / 2)

        for guidance_period in (0.05, 0.3, 1.0, 5.0):
            with self.subTest(guidance_period=guidance_period):
                position, velocity = fly(law, guidance_period=guidance_period)

                self.assertVectorAlmostEqual(
                    position, (200 / math.pi, 200 / math.pi, 0.0)
                )
                self.assertVectorAlmostEqual(velocity, (0.0, 100.0, 0.0))

    def test_speed_is_conserved(self):
        law = ConstantTurnRate(rate=2.0)

        _, velocity = fly(law)

        self.assertAlmostEqual(math.sqrt(sum(v * v for v in velocity)), 100.0)

    def test_no_command_flies_straight(self):
        position, velocity = fly(NoCommand())

        self.assertVectorAlmostEqual(position, (100.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (100.0, 0.0, 0.0))

    def test_only_the_lateral_part_of_the_command_is_used(self):
        # The vehicle model has constant speed: a command along the velocity
        # changes neither the speed nor the path.
        position, velocity = fly(Accelerating())

        self.assertVectorAlmostEqual(position, (100.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (100.0, 0.0, 0.0))


class TestFlyGuidedLawCalls(VectorAssertions, unittest.TestCase):
    # Missile at the origin flying (100, 0, 0); target at (10000, 0, 0) moving
    # (0, 10, 0): out of reach (10000 m > 100 m) and never within the kill
    # radius, so the law is evaluated at every sub-step start.

    def fly_recording(self, dt=1.0, guidance_period=0.25):
        law = Recording()
        fly(
            law,
            dt=dt,
            guidance_period=guidance_period,
            target_position=(10_000.0, 0.0, 0.0),
            target_velocity=(0.0, 10.0, 0.0),
        )
        return law.calls

    def test_law_is_evaluated_once_per_sub_step_at_its_start(self):
        # dt = 1 s, h = 0.25 s: four sub-steps starting at 0, 0.25, 0.5, 0.75 s.
        calls = self.fly_recording()

        self.assertEqual(len(calls), 4)
        for k, state in enumerate(calls):
            with self.subTest(sub_step=k):
                self.assertVectorAlmostEqual(
                    state.position, (100.0 * 0.25 * k, 0.0, 0.0)
                )
                self.assertVectorAlmostEqual(state.velocity, (100.0, 0.0, 0.0))
                self.assertVectorAlmostEqual(
                    state.target_position, (10_000.0, 10.0 * 0.25 * k, 0.0)
                )
                self.assertVectorAlmostEqual(state.target_velocity, (0.0, 10.0, 0.0))

    def test_sub_steps_are_equal_and_cover_the_step(self):
        # h_max = 0.3 s: ceil(1 / 0.3) = 4 sub-steps of 0.25 s.
        calls = self.fly_recording(guidance_period=0.3)

        self.assertEqual(len(calls), 4)
        self.assertVectorAlmostEqual(calls[-1].position, (75.0, 0.0, 0.0))

    def test_a_period_longer_than_the_step_gives_one_sub_step(self):
        calls = self.fly_recording(guidance_period=5.0)

        self.assertEqual(len(calls), 1)

    def test_floating_point_noise_does_not_add_a_sub_step(self):
        # 1 / 0.025 = 40 exactly in real numbers, but the quotient of the
        # doubles may exceed 40 by an ulp.
        calls = self.fly_recording(guidance_period=0.025)

        self.assertEqual(len(calls), 40)

    def test_fractional_step(self):
        # dt = 0.5 s, h_max = 0.05 s: 10 sub-steps; the missile moves 50 m.
        law = Recording()

        position, _ = fly(law, dt=0.5)

        self.assertEqual(len(law.calls), 10)
        self.assertVectorAlmostEqual(position, (50.0, 0.0, 0.0))


class TestFlyGuidedTerminalSnap(VectorAssertions, unittest.TestCase):
    def test_snaps_onto_a_stationary_target_within_reach(self):
        # Target at (30, 40, 0): 50 m away, within the reach 100 m. The
        # missile ends on it, its velocity along the leg at full speed:
        # 100 * (0.6, 0.8, 0) = (60, 80, 0).
        law = Recording()

        position, velocity = fly(law, target_position=(30.0, 40.0, 0.0))

        self.assertVectorAlmostEqual(position, (30.0, 40.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (60.0, 80.0, 0.0))
        self.assertEqual(law.calls, [], "the snap needs no guidance")

    def test_snaps_onto_the_predicted_position_of_a_moving_target(self):
        # Target at (50, -30, 0) moving (0, 30, 0): at t = 1 s it is at
        # (50, 0, 0), 50 m away, within reach.
        position, velocity = fly(
            NoCommand(),
            target_position=(50.0, -30.0, 0.0),
            target_velocity=(0.0, 30.0, 0.0),
        )

        self.assertVectorAlmostEqual(position, (50.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (100.0, 0.0, 0.0))

    def test_snap_applies_only_within_speed_times_step(self):
        # Target 150 m away along +x: out of reach for dt = 1 s (100 m), so
        # the missile flies on its own and falls short; in reach for dt = 2 s
        # (200 m), so it snaps onto the target at 150 m instead of flying on
        # to 200 m.
        out_of_reach, _ = fly(NoCommand(), dt=1.0, target_position=(150.0, 0.0, 0.0))
        in_reach, _ = fly(NoCommand(), dt=2.0, target_position=(150.0, 0.0, 0.0))

        self.assertVectorAlmostEqual(out_of_reach, (100.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(in_reach, (150.0, 0.0, 0.0))

    def test_zero_length_leg_keeps_the_velocity(self):
        # The missile is on the target, which stays: no direction to turn to.
        position, velocity = fly(NoCommand(), target_position=(0.0, 0.0, 0.0))

        self.assertVectorAlmostEqual(position, (0.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (100.0, 0.0, 0.0))


class TestFlyGuidedCrossing(VectorAssertions, unittest.TestCase):
    # Missile and target cross inside the step: they are far apart at both ends
    # of it (no terminal snap), so only the sub-steps can find the pass.
    #
    # Straight flight. Missile at the origin flying (100, 0, 0); target at
    # (52, -520, 0) moving (0, 1000, 0). At t = 0.52 s the missile is at
    # (52, 0, 0) and so is the target (y = -520 + 1000 * 0.52 = 0): a direct
    # hit. At t = 1 s the target is at (52, 480, 0), 482.8 m from the
    # missile's start: out of reach (100 m), so no snap.

    def test_crossing_inside_a_sub_step_is_found(self):
        # h = 0.05 s: the crossing at 0.52 s lies in the 11th sub-step
        # [0.50, 0.55] s (index 10), whose start has the offsets
        #     missile - target = (50, 0) - (52, -20) = (-2, 20) m,
        #     V_r = (100, 0) - (0, 1000) = (100, -1000) m/s,
        # so t* = -(-2 * 100 + 20 * (-1000)) / (100^2 + 1000^2)
        #       = 20,200 / 1,010,000 = 0.02 s (inside [0, 0.05]) and
        #     miss = (-2, 20) + 0.02 * (100, -1000) = (0, 0).
        # The ten sub-steps before it are at least 20 m apart (the separation
        # at t = 0.50 s), outside the kill radius of 1 m. The step ends at the
        # target's end position, riding along at the miss vector 0, with the
        # velocity at the pass, here the unchanged one.
        law = Recording()

        position, velocity = fly(
            law,
            target_position=(52.0, -520.0, 0.0),
            target_velocity=(0.0, 1000.0, 0.0),
        )

        self.assertVectorAlmostEqual(position, (52.0, 480.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (100.0, 0.0, 0.0))
        self.assertEqual(len(law.calls), 11, "the pass ends the step in sub-step 10")

    # Turning flight: here the sub-steps matter, because the missile is only
    # linear within a sub-step. The law turns left at Omega = pi / 2 rad/s,
    # V = 100 m/s, so at t = 0.5 s the heading has turned by pi / 4 and the
    # missile is at
    #     p = (V / Omega) (sin(pi / 4), 1 - cos(pi / 4))
    #       = (200 / pi) (sqrt(2) / 2, 1 - sqrt(2) / 2) = (45.02, 18.65, 0) m.
    # The target moves (0, 1000, 0) and starts at p - (0, 500, 0), so it
    # passes through p at t = 0.5 s as well and ends at p + (0, 500, 0).

    def fly_turning_crossing(self, guidance_period):
        p = (
            (200 / math.pi) * math.sqrt(2) / 2,
            (200 / math.pi) * (1 - math.sqrt(2) / 2),
            0.0,
        )
        position, velocity = fly(
            ConstantTurnRate(rate=math.pi / 2),
            guidance_period=guidance_period,
            target_position=(p[0], p[1] - 500.0, 0.0),
            target_velocity=(0.0, 1000.0, 0.0),
        )
        return p, position, velocity

    def test_crossing_on_a_curved_path_is_found_with_small_sub_steps(self):
        # h = 0.05 s: t = 0.5 s is the end of the 10th sub-step. fly_arc
        # reaches p exactly there, so the offset to the target is 0 and the
        # step ends riding along at p + (0, 500, 0), flying at the heading of
        # that instant, V (cos(pi / 4), sin(pi / 4)) = (50 sqrt(2), 50 sqrt(2)).
        p, position, velocity = self.fly_turning_crossing(guidance_period=0.05)

        self.assertVectorAlmostEqual(position, (p[0], p[1] + 500.0, 0.0))
        self.assertVectorAlmostEqual(
            velocity, (50 * math.sqrt(2), 50 * math.sqrt(2), 0.0)
        )

    def test_crossing_on_a_curved_path_is_missed_by_a_single_sub_step(self):
        # One sub-step of 1 s replaces the arc by its chord from the origin to
        # q = (200 / pi, 200 / pi) (a quarter circle), flown at the constant
        # velocity (200 / pi, 200 / pi) m/s. Offset at the start and relative
        # velocity, with p = (45.02, 18.65):
        #     d_0 = (0, 0) - (p_x, p_y - 500) = (-45.02, 481.35) m,
        #     V_r = (63.66, 63.66) - (0, 1000) = (63.66, -936.34) m/s.
        # The miss distance is |d_0 x V_r| / |V_r|
        #     = |(-45.02)(-936.34) - 481.35 * 63.66| / 938.5
        #     = |42,154 - 30,643| / 938.5 = 12.3 m,
        # more than the kill radius of 1 m: no hit, the quarter circle is
        # flown to its end.
        _, position, velocity = self.fly_turning_crossing(guidance_period=5.0)

        self.assertVectorAlmostEqual(position, (200 / math.pi, 200 / math.pi, 0.0))
        self.assertVectorAlmostEqual(velocity, (0.0, 100.0, 0.0))


class TestFlyGuidedSweptPass(VectorAssertions, unittest.TestCase):
    # Missile at the origin flying (300, 0, 0), no command; target at
    # (150, -999, 0) moving (0, 2000, 0). The target's position at t = 1 s is
    # (150, 1001, 0), 1012 m away: no snap (reach 300 m).
    #
    # Closest approach: d0 = missile - target = (-150, 999), relative velocity
    # V_r = (300, -2000); d0 . V_r = -45,000 - 1,998,000 = -2,043,000 and
    # |V_r|^2 = 4,090,000, so at t* = 0.4995 s (inside the sub-step
    # [0.45, 0.50] s)
    #     miss = d0 - (d0 . V_r / |V_r|^2) V_r = (-60, -9) / 409 m,
    #     |miss| = |d0 x V_r| / |V_r| = 300 / sqrt(4,090,000) = 0.1483 m.
    # The separation at the sub-step boundaries is 1.0 m at best (t = 0.5 s).

    def fly_pass(self, kill_radius):
        return fly_guided(
            position=(0.0, 0.0, 0.0),
            velocity=(300.0, 0.0, 0.0),
            target_position=(150.0, -999.0, 0.0),
            target_velocity=(0.0, 2000.0, 0.0),
            dt=1.0,
            law=NoCommand(),
            speed=300.0,
            guidance_period=0.05,
            kill_radius=kill_radius,
        )

    def test_pass_within_the_kill_radius_ends_the_step_at_the_miss_vector(self):
        # 0.5 m lies between the closest approach (0.148 m) and the best
        # sampled separation (1.0 m): only the closed form finds the pass.
        position, velocity = self.fly_pass(kill_radius=0.5)

        # The missile rides along with the target: R_T(1 s) + miss.
        self.assertVectorAlmostEqual(
            position, (150.0 - 60.0 / 409.0, 1001.0 - 9.0 / 409.0, 0.0)
        )
        self.assertVectorAlmostEqual(velocity, (300.0, 0.0, 0.0))

    def test_pass_outside_the_kill_radius_flies_on(self):
        # 0.1 m < 0.148 m: no hit, straight flight to (300, 0, 0).
        position, velocity = self.fly_pass(kill_radius=0.1)

        self.assertVectorAlmostEqual(position, (300.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(velocity, (300.0, 0.0, 0.0))


class TestLaunchVelocity(VectorAssertions, unittest.TestCase):
    def test_towards_a_stationary_target(self):
        # Target at (3000, 4000, 0): 5000 m away along (0.6, 0.8, 0).
        v = launch_velocity(
            position=(0.0, 0.0, 0.0),
            target_position=(3000.0, 4000.0, 0.0),
            target_velocity=(0.0, 0.0, 0.0),
            speed=100.0,
        )

        self.assertVectorAlmostEqual(v, (60.0, 80.0, 0.0))

    def test_depends_only_on_the_relative_position(self):
        v = launch_velocity(
            position=(100.0, 200.0, 30.0),
            target_position=(3100.0, 4200.0, 30.0),
            target_velocity=(0.0, 0.0, 0.0),
            speed=100.0,
        )

        self.assertVectorAlmostEqual(v, (60.0, 80.0, 0.0))

    def test_towards_the_predicted_intercept_point_of_a_moving_target(self):
        # Target at (8000, 0, 0) moving (0, 60, 0), speed 100: |R + V_T t| =
        # 100 t gives 64e6 + 3600 t^2 = 10,000 t^2, t = 8000 / 80 = 100 s,
        # intercept point (8000, 6000, 0), direction (0.8, 0.6, 0).
        v = launch_velocity(
            position=(0.0, 0.0, 0.0),
            target_position=(8000.0, 0.0, 0.0),
            target_velocity=(0.0, 60.0, 0.0),
            speed=100.0,
        )

        self.assertVectorAlmostEqual(v, (80.0, 60.0, 0.0))

    def test_along_the_line_of_sight_if_there_is_no_intercept(self):
        # Target at (3000, 4000, 0) receding at 500 m/s along the LOS, faster
        # than the missile (100 m/s).
        v = launch_velocity(
            position=(0.0, 0.0, 0.0),
            target_position=(3000.0, 4000.0, 0.0),
            target_velocity=(300.0, 400.0, 0.0),
            speed=100.0,
        )

        self.assertVectorAlmostEqual(v, (60.0, 80.0, 0.0))

    def test_zero_if_the_missile_is_on_the_target(self):
        v = launch_velocity(
            position=(1.0, 2.0, 3.0),
            target_position=(1.0, 2.0, 3.0),
            target_velocity=(10.0, 0.0, 0.0),
            speed=100.0,
        )

        self.assertEqual(v, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
