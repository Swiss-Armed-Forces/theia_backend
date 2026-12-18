import datetime
import math

import pydantic

from theia.config import UNKNOWN_ID
from theia.coordinates import CoordinateTransformations
from theia.distance import line_of_sight_distance
from theia.effectors import DirectFireEffector, IndirectFireEffector
from theia.guidance import Vector, norm, scale
from theia.guidance_law import AbstractGuidanceLaw, ProportionalNavigation
from theia.guided_flight import fly_guided, launch_velocity
from theia.terrain import AbstractTerrainModel
from theia.types import (
    AbstractEffector,
    ConcreteRcsModel,
    Controller,
    KillEvent,
    Point,
    Shot,
    SituationalPicture,
    Target,
    TargetInfo,
    Velocity,
)


_FUEL_TOLERANCE = 1e-9
"""
Relative tolerance of the fuel check in ``HomingSystem._get_next_position``.
``travelled_dist`` is summed from distances between ECEF positions of the
order of 6e6 m, which carry noise of ~1e-9 m. Without a tolerance, a missile
that has exactly enough fuel for a step (e. g. 600.0000000026 m travelled of
900 m, with 300 m per step) is judged to be 1e-11 s short and self-destructs
one step early. The tolerance (~1e-9 relative, i. e. 0.3 micrometres per
300 m step) is far below any physical effect.
"""


class HomingSystem(Controller):
    """
    A target-seeking effector that steers with a pluggable guidance law.

    The system flies at constant speed towards an assigned track. The
    ``guidance`` law (by default *pure proportional navigation*, PN: it turns
    proportionally to how fast the line of sight to the target rotates, and
    flies straight on a collision course) commands the turns. It tries to get
    as close as possible to its target until it runs out of fuel.
    The system commits suicide if it runs out of fuel or the assigned track disappears.

    See :ref:`homing_system` for the guidance law, the simulation step
    (launch heading, terminal snap, guidance sub-steps, swept closest-approach
    check) and the design decisions.

    Loitering behaviour is not implemented in this class, but can be realised
    via a target assignment wrapper class (not implemented as of ``v0.2.0``).

    Examples of such systems are PAC-2/3 missiles or interceptor drones such as
    Sting.

    Assumptions:

    - Constant speed; the same in all directions,
      i. e. climbing / descending is the same as turning left / right. There
      is no turn (acceleration) limit.
    - Constant fuel consumption.
    - The homing effector will try to get as close to the assigned target as
      possible, even if it cannot be reached.
    """

    target_id: int
    """Target ID of the system itself"""
    info: TargetInfo
    speed: float
    """Cruise speed [m / s]"""
    max_dist: float
    """Maximum distance the effector can travel before committing suicide [m]"""
    point: Point
    """Position"""
    velocity: Velocity = Velocity(vx=0.0, vy=0.0, vz=0.0)
    """
    Instantaneous velocity in ECEF coordinates [m / s]: Of magnitude ``speed``
    once the system has flown its first step, zero before.
    """
    rcs: ConcreteRcsModel
    effector: DirectFireEffector
    assigned_track_id: str
    """The tracked target to be destroyed"""
    terrain: AbstractTerrainModel
    source_effector: IndirectFireEffector
    """
    The launcher effector that fired this projectile. Its
    ``n_in_flight`` counter is decremented once this projectile is
    destroyed.
    """
    guidance: AbstractGuidanceLaw = pydantic.Field(
        default_factory=ProportionalNavigation
    )
    """
    Guidance law that steers the system.
    One instance per system: a law may keep internal state.
    """
    guidance_period: float = pydantic.Field(default=0.05, gt=0.0)
    """
    Maximum guidance sub-step [s]. The guidance law is evaluated once per
    sub-step; a simulation step is divided into ``ceil(dt / guidance_period)``
    equal sub-steps. The error of the flight is first order in this period.
    """
    # Do not implement the radar sensor yet (KISS and YAGNI principles).
    # radar_sensor: MonostaticSensor | None
    name: str = ""
    travelled_dist: float = 0
    """Distance travelled so far [m]"""

    _next_velocity: Vector | None = pydantic.PrivateAttr(default=None)
    """
    Velocity at the end of the step computed by ``_get_next_position``, handed
    to ``update`` (which also applies the new point). ``None`` if there is none.
    """

    @pydantic.model_validator(mode="after")
    def _mark_effector_self_destructing(self) -> "HomingSystem":
        # The system destroys itself with its shot (see on_event).
        self.effector.self_destructs = True
        return self

    def on_event(self, event):
        if isinstance(event, Shot) and event.shooter.id == self.effector.id:
            # Commit suicide.
            self._commit_suicide(event.time)

    def update(
        self,
        situational_picture: SituationalPicture,
        dt: datetime.timedelta,
    ):
        p = self._get_next_position(situational_picture, dt)
        if p is None:
            return
        self.firing_effectors = self._get_firing_effectors(situational_picture, dt)
        old_x, old_y, old_z = CoordinateTransformations.geodetic_to_cartesian(
            self.point.lat, self.point.lon, self.point.alt
        )
        new_x, new_y, new_z = CoordinateTransformations.geodetic_to_cartesian(
            p.lat, p.lon, p.alt
        )
        self.travelled_dist += math.sqrt(
            (new_x - old_x) ** 2 + (new_y - old_y) ** 2 + (new_z - old_z) ** 2
        )
        # The guidance state, not the displacement over dt: the missile flies
        # arcs, and its speed is constant.
        if self._next_velocity is not None:
            vx, vy, vz = self._next_velocity
            self.velocity = Velocity(vx=vx, vy=vy, vz=vz)
            self._next_velocity = None
        self.point = p
        self.targets = self._get_targets()

    def _commit_suicide(self, time: datetime.datetime):
        self.source_effector.n_in_flight -= 1
        self._broadcast_event(
            KillEvent(
                id=UNKNOWN_ID,
                time=time,
                target_id=self.target_id,
                party=self.info.party,
                target_name=self.name,
            )
        )

    def _get_next_position(
        self,
        situational_picture: SituationalPicture,
        dt: datetime.timedelta,
    ) -> Point | None:
        """
        Fly one simulation step.

        Returns the position at the end of the step, or ``None`` if the system
        committed suicide. The velocity at the end of the step is left in
        ``_next_velocity`` for ``update``. See :ref:`homing_system` for the
        algorithm.
        """
        t = situational_picture.time
        dt_seconds = dt.total_seconds()
        seconds_left = (self.max_dist - self.travelled_dist) / self.speed
        if seconds_left < dt_seconds * (1.0 - _FUEL_TOLERANCE):
            self._commit_suicide(t)
            return None

        track = next(
            (
                track
                for track in situational_picture.enemy_targets
                if track.id == self.assigned_track_id
            ),
            None,
        )
        if track is None:
            self._commit_suicide(t)
            return None

        position: Vector = CoordinateTransformations.geodetic_to_cartesian(
            self.point.lat,
            self.point.lon,
            self.point.alt,
        )
        # The track is evaluated once per step; the target moves linearly
        # within the step.
        x, vx, y, vy, z, vz = track(t)
        target_position: Vector = (x, y, z)
        target_velocity: Vector = (vx, vy, vz)

        velocity = self._current_velocity(position, target_position, target_velocity)

        if dt_seconds <= 0.0:
            self._next_velocity = velocity
            return self.point

        end_position, end_velocity = fly_guided(
            position,
            velocity,
            target_position,
            target_velocity,
            dt_seconds,
            law=self.guidance,
            speed=self.speed,
            guidance_period=self.guidance_period,
            kill_radius=self.effector.combat_range,
        )

        self._next_velocity = end_velocity
        lat, lon, alt = CoordinateTransformations.cartesian_to_geodetic(*end_position)
        return Point(lat=lat, lon=lon, alt=alt)

    def _current_velocity(
        self,
        position: Vector,
        target_position: Vector,
        target_velocity: Vector,
    ) -> Vector:
        """
        Velocity at the start of the step, of magnitude ``speed``.

        Before the first step there is none: the system is launched, see
        ``launch_velocity``.
        """
        speed = norm(self.velocity.as_tuple())
        if speed > 0.0:
            return scale(self.speed / speed, self.velocity.as_tuple())
        return launch_velocity(position, target_position, target_velocity, self.speed)

    def _get_targets(self) -> list[Target]:
        return [
            Target(
                id=self.target_id,
                is_stationary=False,
                name=self.name,
                info=self.info,
                point=self.point,
                cross_section_model=self.rcs,
                velocity=self.velocity,
                receiver=None,
                transmitter=None,
            ),
        ]

    def _get_firing_effectors(
        self,
        situational_picture: SituationalPicture,
        dt: datetime.timedelta,
    ) -> list[tuple[AbstractEffector, Point]]:
        track = next(
            (
                track
                for track in situational_picture.enemy_targets
                if track.id == self.assigned_track_id
            ),
            None,
        )
        if track is None:
            return []

        # Queried at situational_picture.time, not +dt.
        # See "Fight before updating the world" in Simulator.advance: the
        # ground-truth targets used for shot association in
        # Simulator._execute_attacks are also still at situational_picture.time,
        # so extrapolating the track to the future here would introduce a
        # ~|velocity| * dt offset and every real hit would be misclassified
        # as an unassociated tracking error.
        x, vx, y, vy, z, vz = track(situational_picture.time)
        p_target = CoordinateTransformations.cartesian_to_geodetic(x, y, z)
        p_target = Point(lat=p_target[0], lon=p_target[1], alt=p_target[2])

        d = line_of_sight_distance(
            p_target.lat,
            p_target.lon,
            p_target.alt,
            self.point.lat,
            self.point.lon,
            self.point.alt,
        )
        if d <= self.effector.combat_range and self.terrain.has_line_of_sight(
            p_target, self.point
        ):
            self.effector.point = self.point
            return [(self.effector, p_target)]
        else:
            return []
