import unittest

import pydantic

from theia.guidance_law import (
    AbstractGuidanceLaw,
    GuidanceInput,
    ProportionalNavigation,
)


def make_input(
    position=(0.0, 0.0, 0.0),
    velocity=(300.0, 0.0, 0.0),
    target_position=(1000.0, 0.0, 0.0),
    target_velocity=(0.0, 100.0, 0.0),
) -> GuidanceInput:
    return GuidanceInput(
        position=position,
        velocity=velocity,
        target_position=target_position,
        target_velocity=target_velocity,
    )


class TestAbstractGuidanceLaw(unittest.TestCase):
    def test_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            AbstractGuidanceLaw()

    def test_subclass_without_acceleration_cannot_be_instantiated(self):
        class Incomplete(AbstractGuidanceLaw):
            pass

        with self.assertRaises(TypeError):
            Incomplete()

    def test_subclass_with_acceleration_works_as_a_pydantic_field(self):
        class Constant(AbstractGuidanceLaw):
            def acceleration(self, state):
                return (1.0, 2.0, 3.0)

        class Holder(pydantic.BaseModel):
            law: AbstractGuidanceLaw

        holder = Holder(law=Constant())

        self.assertEqual(holder.law.acceleration(make_input()), (1.0, 2.0, 3.0))


class TestGuidanceInput(unittest.TestCase):
    def test_is_immutable(self):
        state = make_input()

        with self.assertRaises(AttributeError):
            state.position = (1.0, 2.0, 3.0)


class TestProportionalNavigation(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected, places=9):
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            self.assertAlmostEqual(
                a, e, places=places, msg=f"component {i}: {actual} != {expected}"
            )

    def test_is_a_guidance_law(self):
        self.assertIsInstance(ProportionalNavigation(), AbstractGuidanceLaw)

    # Worked example. Missile at the origin flying (300, 0, 0), target at
    # R = (1000, 0, 0) moving (0, 100, 0), so V_r = (0, 100, 0) - (300, 0, 0)
    # = (-300, 100, 0).
    #   omega = (R x V_r) / |R|^2
    #         = (0, 0, 1000 * 100 - 0 * (-300)) / 1000^2 = (0, 0, 0.1) rad/s
    #   a = G (omega x V_M) = G * (0, 0.1 * 300, 0) = G * (0, 30, 0)
    # omega x V_M = (0, 0, 0.1) x (300, 0, 0)
    #             = (0 * 0 - 0.1 * 0, 0.1 * 300 - 0 * 0, 0) = (0, 30, 0).

    def test_worked_example(self):
        law = ProportionalNavigation(gain=3.0)

        self.assertVectorAlmostEqual(law.acceleration(make_input()), (0.0, 90.0, 0.0))

    def test_command_points_to_the_side_the_target_drifts_to(self):
        # Target drifting to -y: omega = (0, 0, -0.1), a = 3 * (0, -30, 0).
        law = ProportionalNavigation(gain=3.0)

        a = law.acceleration(make_input(target_velocity=(0.0, -100.0, 0.0)))

        self.assertVectorAlmostEqual(a, (0.0, -90.0, 0.0))

    def test_linear_in_the_gain(self):
        a = ProportionalNavigation(gain=6.0).acceleration(make_input())

        self.assertVectorAlmostEqual(a, (0.0, 180.0, 0.0))

    def test_zero_gain_commands_nothing(self):
        a = ProportionalNavigation(gain=0.0).acceleration(make_input())

        self.assertVectorAlmostEqual(a, (0.0, 0.0, 0.0))

    def test_collision_course_commands_nothing(self):
        # R = (1000, -1000, 0) and V_r = (0, 100, 0) - (100, 0, 0) =
        # (-100, 100, 0) are parallel: R x V_r = 1000 * 100 - (-1000)(-100)
        # = 0, so omega = 0.
        state = make_input(
            velocity=(100.0, 0.0, 0.0),
            target_position=(1000.0, -1000.0, 0.0),
            target_velocity=(0.0, 100.0, 0.0),
        )

        a = ProportionalNavigation(gain=4.0).acceleration(state)

        self.assertVectorAlmostEqual(a, (0.0, 0.0, 0.0))

    def test_uses_the_position_relative_to_the_target(self):
        # The worked example shifted by (500, -200, 40): omega and V_r only
        # depend on the differences, so the command is the same.
        shift = (500.0, -200.0, 40.0)
        state = make_input(
            position=shift,
            target_position=(1500.0, -200.0, 40.0),
        )

        a = ProportionalNavigation(gain=3.0).acceleration(state)

        self.assertVectorAlmostEqual(a, (0.0, 90.0, 0.0))

    def test_default_gain_is_4(self):
        self.assertEqual(ProportionalNavigation().gain, 4.0)

    # A negative gain would steer the missile away from the line-of-sight
    # rotation, i. e. destabilise the guidance: valid gains are >= 0.

    def assertGainRejected(self, build):
        with self.assertRaises(pydantic.ValidationError) as context:
            build()
        errors = context.exception.errors()
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["loc"], ("gain",))

    def test_negative_gain_is_rejected(self):
        for gain in (-1.0, -0.5, -1e-9, float("-inf")):
            with self.subTest(gain=gain):
                self.assertGainRejected(lambda: ProportionalNavigation(gain=gain))

    def test_negative_gain_is_rejected_when_validating_a_dict(self):
        self.assertGainRejected(
            lambda: ProportionalNavigation.model_validate(
                {"type": "proportional_navigation", "gain": -3.0}
            )
        )

    def test_negative_gain_is_rejected_when_validating_json(self):
        self.assertGainRejected(
            lambda: ProportionalNavigation.model_validate_json(
                '{"type": "proportional_navigation", "gain": -3.0}'
            )
        )

    def test_not_a_number_gain_is_rejected(self):
        # NaN >= 0 is false, so the bound check rejects it as well.
        self.assertGainRejected(lambda: ProportionalNavigation(gain=float("nan")))

    # An infinite gain would give a NaN command (inf * 0 for a vanishing line-
    # of-sight rate) and is not a gain at all: valid gains are finite.

    def test_infinite_gain_is_rejected(self):
        for gain in (float("inf"), float("-inf")):
            with self.subTest(gain=gain):
                self.assertGainRejected(lambda: ProportionalNavigation(gain=gain))

    def test_infinite_gain_is_rejected_when_validating_a_dict(self):
        self.assertGainRejected(
            lambda: ProportionalNavigation.model_validate(
                {"type": "proportional_navigation", "gain": float("inf")}
            )
        )

    # The gain is validated when it is assigned as well, not only when the law
    # is constructed: an invalid assignment must not leave an invalid law behind.

    def test_valid_gain_can_be_assigned(self):
        law = ProportionalNavigation(gain=3.0)

        law.gain = 5.0

        self.assertEqual(law.gain, 5.0)

    def test_invalid_gain_assignment_is_rejected_and_keeps_the_old_gain(self):
        for gain in (-1.0, float("-inf"), float("inf"), float("nan")):
            with self.subTest(gain=gain):
                law = ProportionalNavigation(gain=3.0)

                self.assertGainRejected(lambda: setattr(law, "gain", gain))

                self.assertEqual(law.gain, 3.0)

    def test_zero_gain_is_valid(self):
        self.assertEqual(ProportionalNavigation(gain=0.0).gain, 0.0)

    def test_type_tag(self):
        self.assertEqual(ProportionalNavigation().type, "proportional_navigation")

    def test_json_round_trip(self):
        law = ProportionalNavigation(gain=2.5)

        restored = ProportionalNavigation.model_validate_json(law.model_dump_json())

        self.assertEqual(restored, law)

    def test_validates_from_json_with_type_tag(self):
        law = ProportionalNavigation.model_validate(
            {"type": "proportional_navigation", "gain": 3.0}
        )

        self.assertEqual(law.gain, 3.0)

    def test_unknown_type_tag_is_rejected(self):
        with self.assertRaises(pydantic.ValidationError):
            ProportionalNavigation.model_validate({"type": "pure_pursuit", "gain": 3.0})


if __name__ == "__main__":
    unittest.main()
