"""
Guidance and kinematics for homing projectiles.

Pure functions on Cartesian 3-vectors (ECEF in Theia): no side effects, no
coordinate conversions. Vectors can be given as any sequence of three
numbers and are returned as tuples of three floats; plain Python arithmetic
is faster than NumPy for single 3-vectors.

The guidance law is pure proportional navigation as formulated in
G. M. Siouris, *Missile Guidance and Control Systems* (Springer, 2004). See
``doc/source/concepts/homing_system.rst`` for the design.
"""

import math
from collections.abc import Sequence

Vector = tuple[float, float, float]
VectorLike = Sequence[float]

_SMALL_TURN_ANGLE = 1e-4
"""
Below this turn angle [rad] ``fly_arc`` evaluates sin(x)/x and
(1 - cos(x))/x by their Taylor series, which avoids cancellation; the
truncation error is O(x^4), i.e. below 1e-16 relative.
"""


# Vector arithmetic on 3-vectors, shared with ``theia.guidance_law`` and
# ``theia.guided_flight``.


def dot(a: VectorLike, b: VectorLike) -> float:
    """Dot product a . b."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: VectorLike, b: VectorLike) -> Vector:
    """Cross product a x b."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def add(a: VectorLike, b: VectorLike) -> Vector:
    """Sum a + b."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: VectorLike, b: VectorLike) -> Vector:
    """Difference a - b."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(s: float, a: VectorLike) -> Vector:
    """Product s * a of the scalar s and the vector a."""
    return (s * a[0], s * a[1], s * a[2])


def norm(a: VectorLike) -> float:
    """Euclidean length ``|a|``."""
    return math.sqrt(dot(a, a))


def line_of_sight_rate(r_rel: VectorLike, v_rel: VectorLike) -> Vector:
    """
    Angular rate vector of the line of sight (LOS) from missile to target.

    Parameters
    ----------
    r_rel : VectorLike
        Relative position, target minus missile [m]
    v_rel : VectorLike
        Relative velocity, target minus missile [m/s]

    Returns
    -------
    Vector
        omega = (r_rel x v_rel) / (r_rel . r_rel) [rad/s]; zero if
        ``r_rel`` is zero (missile on the target).
    """
    r_squared = dot(r_rel, r_rel)
    if r_squared == 0.0:
        return (0.0, 0.0, 0.0)
    return scale(1.0 / r_squared, cross(r_rel, v_rel))


def proportional_navigation(
    r_rel: VectorLike,
    v_rel: VectorLike,
    v_missile: VectorLike,
    gain: float,
) -> Vector:
    """
    Lateral acceleration command of pure proportional navigation.

    a = gain * (omega x v_missile), with omega the LOS rate. Its direction is
    the unit lift vector (omega x V_M) / ``|omega x V_M|`` and its magnitude
    gain * ``|omega x V_M|``. It is perpendicular to ``v_missile``, so it only
    turns the missile and never changes its speed. No division by
    ``|omega x V_M|`` is needed, so a vanishing command (collision course,
    omega parallel to the flight direction) is exactly zero.

    Parameters
    ----------
    r_rel : VectorLike
        Relative position, target minus missile [m]
    v_rel : VectorLike
        Relative velocity, target minus missile [m/s]
    v_missile : VectorLike
        Missile velocity [m/s]
    gain : float
        Navigation gain G1 (dimensionless, typically 3 to 5)

    Returns
    -------
    Vector
        Commanded acceleration [m/s^2]
    """
    omega = line_of_sight_rate(r_rel, v_rel)
    return scale(gain, cross(omega, v_missile))


def fly_arc(
    position: VectorLike,
    velocity: VectorLike,
    acceleration: VectorLike,
    h: float,
) -> tuple[Vector, Vector]:
    """
    Fly at constant speed for ``h`` seconds with a constant turn.

    The acceleration is held constant relative to the missile (constant
    magnitude, perpendicular to the current velocity, fixed turn plane), so
    the missile flies an exact circular arc. With e1 = v / V,
    e2 = a / ``|a|`` and turn rate W = ``|a|`` / V::

        v(h) = V (cos(W h) e1 + sin(W h) e2)
        p(h) = p + V h (sin(W h) / (W h) e1 + (1 - cos(W h)) / (W h) e2)

    Any component of ``acceleration`` along ``velocity`` is ignored: it
    would change the speed, which is constant by assumption.

    Parameters
    ----------
    position : VectorLike
        Start position [m]
    velocity : VectorLike
        Start velocity [m/s]; its magnitude is the constant speed
    acceleration : VectorLike
        Lateral acceleration [m/s^2]
    h : float
        Duration [s]

    Returns
    -------
    tuple[Vector, Vector]
        Position [m] and velocity [m/s] after ``h`` seconds
    """
    speed = norm(velocity)
    if speed == 0.0:
        return (tuple(map(float, position)), (0.0, 0.0, 0.0))
    e1 = scale(1.0 / speed, velocity)
    lateral = add(acceleration, scale(-dot(acceleration, e1), e1))
    lateral_magnitude = norm(lateral)
    if lateral_magnitude == 0.0:
        return (add(position, scale(h, velocity)), tuple(map(float, velocity)))
    e2 = scale(1.0 / lateral_magnitude, lateral)
    angle = lateral_magnitude / speed * h

    if angle < _SMALL_TURN_ANGLE:
        angle_squared = angle * angle
        sin_over_angle = 1.0 - angle_squared / 6.0
        one_minus_cos_over_angle = angle / 2.0 - angle * angle_squared / 24.0
    else:
        sin_over_angle = math.sin(angle) / angle
        one_minus_cos_over_angle = (1.0 - math.cos(angle)) / angle

    displacement = add(
        scale(speed * h * sin_over_angle, e1),
        scale(speed * h * one_minus_cos_over_angle, e2),
    )
    new_velocity = add(
        scale(speed * math.cos(angle), e1),
        scale(speed * math.sin(angle), e2),
    )
    return (add(position, displacement), new_velocity)


def intercept_time(
    r_rel: VectorLike,
    v_target: VectorLike,
    speed: float,
) -> float | None:
    """
    Earliest time at which a missile flying straight can meet the target.

    The target keeps its velocity; the missile flies straight at ``speed``
    from its current position. They meet at the earliest t >= 0 with
    ``|r_rel + v_target t| = speed t``, i.e. the positive root of

        (v_target . v_target - speed^2) t^2 + 2 (r_rel . v_target) t
            + r_rel . r_rel = 0.

    ``r_rel + v_target * t`` is then the predicted intercept point relative
    to the missile (collision course).

    Parameters
    ----------
    r_rel : VectorLike
        Relative position, target minus missile [m]
    v_target : VectorLike
        Target velocity [m/s]
    speed : float
        Missile speed [m/s], > 0

    Returns
    -------
    float | None
        Intercept time [s]; 0 if the missile is on the target; None if no
        intercept exists (target faster than the missile and receding or
        passing too far away, or as fast and not approaching).
    """
    c = dot(r_rel, r_rel)
    if c == 0.0:
        return 0.0
    a = dot(v_target, v_target) - speed * speed
    b = 2.0 * dot(r_rel, v_target)

    if abs(a) <= 1e-12 * speed * speed:
        # Target as fast as the missile: linear equation b t + c = 0.
        return -c / b if b < 0.0 else None

    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    # Numerically stable roots. The textbook (-b +- sqrt(D)) / (2 a) subtracts
    # two nearly equal numbers for one of the roots when b^2 >> 4 a c, which
    # loses precision. Instead, add two numbers of the same sign:
    #     q = -(b + sign(b) sqrt(D)) / 2
    # and take t1 = q / a. The product of the roots is c / a (Vieta), so the
    # other root is t2 = c / (a t1) = c / q.
    sqrt_discriminant = math.sqrt(discriminant)
    q = -0.5 * (b + math.copysign(sqrt_discriminant, b))
    # Only t > 0 is an intercept (t < 0 lies behind the missile). q == 0
    # would divide by zero in c / q; it needs b == 0 and D == 0, hence
    # c == 0, which returned above, so the guard only protects against
    # floating-point underflow of 4 a c.
    roots = [root for root in (q / a, c / q) if root > 0.0] if q != 0.0 else []
    # Two positive roots are possible (e.g. a faster target approaching
    # head-on): the earliest one is the intercept.
    return min(roots) if roots else None


def closest_approach(
    missile_offset: VectorLike,
    relative_velocity: VectorLike,
    duration: float,
) -> tuple[float, Vector]:
    """
    Closest approach of missile and target within a time interval.

    Both move with constant velocity over the interval, so the missile's
    offset from the target changes linearly,
    offset(t) = missile_offset + relative_velocity * t, and the distance is
    smallest at t = -missile_offset . relative_velocity
    / ``|relative_velocity|^2``, clamped to [0, duration].

    Parameters
    ----------
    missile_offset : VectorLike
        Position of the missile relative to the target at the start of the
        interval, missile minus target [m]. Note the sign: the opposite of
        ``r_rel`` in the other functions.
    relative_velocity : VectorLike
        Missile minus target velocity [m/s]
    duration : float
        Length of the interval [s], >= 0

    Returns
    -------
    tuple[float, Vector]
        ``t_closest``, the time of the smallest distance in
        [0, ``duration``] [s], and ``miss_vector``, offset(t_closest) [m],
        whose length is the miss distance.
    """
    speed_squared = dot(relative_velocity, relative_velocity)
    if speed_squared == 0.0:
        t_closest = 0.0
    else:
        t_closest = -dot(missile_offset, relative_velocity) / speed_squared
        t_closest = min(max(t_closest, 0.0), duration)
    return (t_closest, add(missile_offset, scale(t_closest, relative_velocity)))
