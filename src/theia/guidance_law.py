"""
Guidance laws: the interface between a flying system and its steering.

A guidance law maps the kinematic state of the vehicle and its target to a
commanded acceleration. It knows nothing about how the vehicle is integrated,
launched or terminated; that is the job of ``theia.guided_flight``. Laws are
pydantic models, so they can be selected and parameterised in a scenario file
(via a ``type`` tag) and carried by a system such as ``HomingSystem``.

To add a law, subclass ``AbstractGuidanceLaw``, give it a ``type: Literal[...]``
tag if it is to be configured in JSON, and implement ``acceleration``. See
``doc/source/concepts/homing_system.rst``.
"""

import abc
from typing import Literal, NamedTuple

import pydantic

from theia.guidance import Vector, VectorLike, proportional_navigation, sub


class GuidanceInput(NamedTuple):
    """
    Kinematic state at one instant, in ECEF coordinates. Immutable.

    A ``NamedTuple`` rather than a frozen dataclass: it is built once per
    guidance sub-step, and construction takes 0.32 instead of 0.52 microseconds.

    Fields may be added later (e.g. the target's acceleration) with default
    values, so that existing laws keep working.
    """

    position: VectorLike
    """Vehicle position [m]"""
    velocity: VectorLike
    """Vehicle velocity [m / s]; its magnitude is the vehicle's speed"""
    target_position: VectorLike
    """Target position [m]"""
    target_velocity: VectorLike
    """Target velocity [m / s]"""


class AbstractGuidanceLaw(abc.ABC, pydantic.BaseModel):
    """
    Command law of a vehicle that flies at constant speed.

    A law may keep internal state between calls (a filter, say): there is one
    instance per vehicle.

    Parameters are validated when they are assigned as well as when the law is
    constructed.
    """

    model_config = pydantic.ConfigDict(validate_assignment=True)

    @abc.abstractmethod
    def acceleration(self, state: GuidanceInput) -> Vector:
        """
        Commanded acceleration [m / s^2], in ECEF coordinates.

        Which part of the command takes effect is up to the flight model. The
        constant-speed model of ``theia.guided_flight.fly_guided`` keeps only
        the component perpendicular to ``state.velocity``, which turns the
        vehicle, and discards the component along it, which would change the
        speed. A law may return any acceleration; with that model, an
        along-velocity component has no effect.
        """


class ProportionalNavigation(AbstractGuidanceLaw):
    """
    Pure proportional navigation.

    The command is a = G * (omega x V), with omega the rate of rotation of the
    line of sight. See ``theia.guidance.proportional_navigation``.
    """

    type: Literal["proportional_navigation"] = "proportional_navigation"
    gain: float = pydantic.Field(default=4.0, ge=0.0, allow_inf_nan=False)
    """
    Navigation gain :math:`G_1` (dimensionless, finite, typically 3 to 5). Zero
    means straight flight. A negative gain would steer against the rotation of the
    line of sight and destabilise the guidance.
    """

    def acceleration(self, state: GuidanceInput) -> Vector:
        """
        Commanded acceleration of pure proportional navigation [m / s^2].

        Perpendicular to ``state.velocity``, so it only turns the vehicle.
        """
        return proportional_navigation(
            sub(state.target_position, state.position),
            sub(state.target_velocity, state.velocity),
            state.velocity,
            self.gain,
        )


ConcreteGuidanceLaw = ProportionalNavigation
"""
The guidance laws that can be selected in a scenario. A single-member alias for
now: pydantic only accepts a discriminated union with two or more members. With
a second law this becomes
``Annotated[ProportionalNavigation | Other, pydantic.Field(discriminator="type")]``.
"""
