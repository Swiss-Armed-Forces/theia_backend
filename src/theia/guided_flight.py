"""
Flight of a constant-speed vehicle under a guidance law.

The helpers shared by all systems that fly a guidance law: the launch heading,
sub-stepping, the terminal snap and the swept closest-approach check. They are
pure functions on Cartesian 3-vectors (ECEF in Theia), without coordinate
conversions. The law decides only the commanded acceleration, see
``theia.guidance_law``. See ``doc/source/concepts/homing_system.rst``.
"""

import math

from theia.guidance import (
    Vector,
    VectorLike,
    add,
    closest_approach,
    fly_arc,
    intercept_time,
    norm,
    scale,
    sub,
)
from theia.guidance_law import AbstractGuidanceLaw, GuidanceInput


def launch_velocity(
    position: VectorLike,
    target_position: VectorLike,
    target_velocity: VectorLike,
    speed: float,
) -> Vector:
    """
    Velocity of a vehicle at launch.

    The vehicle is aimed at the predicted intercept point (collision course
    for a target that keeps its velocity), or along the line of sight if there
    is none.

    Parameters
    ----------
    position : VectorLike
        Launch position in ECEF coordinates [m]
    target_position : VectorLike
        Target position in ECEF coordinates [m]
    target_velocity : VectorLike
        Target velocity in ECEF coordinates [m/s]
    speed : float
        Speed of the vehicle [m/s], > 0

    Returns
    -------
    Vector
        Velocity in ECEF coordinates [m/s], of magnitude ``speed``. Zero if the
        vehicle is on the target: there is no direction to fly in.
    """
    r_rel = sub(target_position, position)
    t_intercept = intercept_time(r_rel, target_velocity, speed)
    aim = (
        r_rel
        if t_intercept is None
        else add(r_rel, scale(t_intercept, target_velocity))
    )
    length = norm(aim)
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return scale(speed / length, aim)


def fly_guided(
    position: VectorLike,
    velocity: VectorLike,
    target_position: VectorLike,
    target_velocity: VectorLike,
    dt: float,
    *,
    law: AbstractGuidanceLaw,
    speed: float,
    guidance_period: float,
    kill_radius: float,
) -> tuple[Vector, Vector]:
    """
    Fly a constant-speed vehicle under a guidance law for one step.

    1. Terminal snap: if the target's position at the end of the step is
       within reach (``speed * dt``), fly straight onto it.
    2. Otherwise fly guidance sub-steps. The law is evaluated at the start of
       each, and the vehicle flies the commanded turn as an exact arc. In each
       sub-step, check in closed form whether the vehicle passes the target
       within ``kill_radius``; if so the outcome is decided and the step ends
       with the vehicle riding along with the target at the miss vector.

    The target moves linearly within the step.

    Parameters
    ----------
    position : VectorLike
        Position of the vehicle at the start of the step in ECEF coordinates
        [m]
    velocity : VectorLike
        Velocity of the vehicle at the start of the step in ECEF coordinates
        [m/s]; its magnitude should be ``speed``
    target_position : VectorLike
        Position of the target at the start of the step in ECEF coordinates [m]
    target_velocity : VectorLike
        Velocity of the target in ECEF coordinates [m/s]
    dt : float
        Length of the step [s], > 0
    law : AbstractGuidanceLaw
        Guidance law, evaluated once per sub-step
    speed : float
        Constant speed of the vehicle [m/s]
    guidance_period : float
        Maximum sub-step [s], > 0: a step is divided into
        ``ceil(dt / guidance_period)`` equal sub-steps
    kill_radius : float
        Distance at which a pass counts as a hit [m]

    Returns
    -------
    tuple[Vector, Vector]
        Position [m] and velocity [m/s] of the vehicle at the end of the step,
        in ECEF coordinates

    Notes
    -----
    The vehicle model has constant speed: of the command of the law only the
    part perpendicular to the velocity is realised (``fly_arc`` drops the
    rest), so the vehicle turns but never speeds up or slows down.
    """
    reach = speed * dt
    target_at_end = add(target_position, scale(dt, target_velocity))

    leg = sub(target_at_end, position)
    leg_length = norm(leg)
    if leg_length <= reach:
        # Velocity along the last leg at full speed; unchanged if the leg has
        # no length.
        if leg_length > 0.0:
            velocity = scale(speed / leg_length, leg)
        return target_at_end, tuple(velocity)

    # The tolerance guards against a sub-step count one too large from
    # floating-point noise in the quotient (e.g. 1 / 0.025).
    n_sub_steps = max(1, math.ceil(dt / guidance_period - 1e-9))
    h = dt / n_sub_steps

    for k in range(n_sub_steps):
        target_now = add(target_position, scale(k * h, target_velocity))
        acceleration = law.acceleration(
            GuidanceInput(
                position=position,
                velocity=velocity,
                target_position=target_now,
                target_velocity=target_velocity,
            )
        )
        next_position, next_velocity = fly_arc(position, velocity, acceleration, h)

        # Closest approach within the sub-step, both moving linearly (the
        # vehicle along the chord of its arc).
        t_closest, miss = closest_approach(
            sub(position, target_now),
            sub(scale(1.0 / h, sub(next_position, position)), target_velocity),
            h,
        )
        if norm(miss) <= kill_radius:
            _, velocity_at_closest = fly_arc(
                position, velocity, acceleration, t_closest
            )
            return add(target_at_end, miss), velocity_at_closest

        position, velocity = next_position, next_velocity

    return tuple(position), tuple(velocity)
