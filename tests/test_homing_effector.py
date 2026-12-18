import datetime
import math
import unittest
from unittest.mock import MagicMock, patch

import pydantic

from theia.coordinates import CoordinateTransformations
from theia.effectors import DirectFireEffector, IndirectFireEffector
from theia.guidance_law import AbstractGuidanceLaw, ProportionalNavigation
from theia.simulation.controllers.homing_effector import HomingSystem
from theia.terrain import DummyTerrain
from theia.types import (
    ConstantRcsModel,
    DirectShot,
    KillEvent,
    Party,
    Point,
    Target,
    TargetInfos,
    Velocity,
)

EPOCH = datetime.datetime(2026, 1, 1)


def make_track(x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0):
    """
    Build a fake 'track' callable.

    In the real code, `track(t)` returns (x, vx, y, vy, z, vz) at time t.
    Here we return a constant (non-moving) target regardless of t, which
    is enough for most branch tests. Tests that care about motion can
    build their own callable.
    """

    def _track(_t):
        return (x, vx, y, vy, z, vz)

    return _track


def make_linear_track(p0, v, epoch=EPOCH, track_id=99):
    """Track callable of a target moving with constant velocity ``v`` from ``p0`` at ``epoch``."""

    def _track(t):
        elapsed = (t - epoch).total_seconds()
        x, y, z = (p + vi * elapsed for p, vi in zip(p0, v, strict=True))
        return (x, v[0], y, v[1], z, v[2])

    _track.id = track_id
    return _track


def make_circular_track(center, radius, speed, epoch=EPOCH, track_id=99):
    """Track callable of a target circling counter-clockwise in the x-y plane."""
    angular_rate = speed / radius

    def _track(t):
        phi = angular_rate * (t - epoch).total_seconds()
        return (
            center[0] + radius * math.cos(phi),
            -speed * math.sin(phi),
            center[1] + radius * math.sin(phi),
            speed * math.cos(phi),
            center[2],
            0.0,
        )

    _track.id = track_id
    return _track


def track_position(track, t):
    x, _, y, _, z, _ = track(t)
    return (x, y, z)


def track_velocity(track, t):
    _, vx, _, vy, _, vz = track(t)
    return (vx, vy, vz)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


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


def _point_xyz(point):
    """Position as (x, y, z); valid with the identity coordinate patch."""
    return (point.lat, point.lon, point.alt)


class ConstantTurnRate(AbstractGuidanceLaw):
    """
    Test double: turns left (about +z) at a constant rate [rad/s],
    a = rate * (z x v) = rate * (-v_y, v_x, 0), i. e. an exact circle of
    radius |v| / rate.
    """

    rate: float

    def acceleration(self, state):
        vx, vy, _ = state.velocity
        return (-self.rate * vy, self.rate * vx, 0.0)


class IdentityCoordinatesMixin:
    """
    Patch the coordinate transformations to the identity, so positions can be
    reasoned about as plain (x, y, z) tuples in metres.
    """

    def setUp(self):
        super().setUp()
        for name, side_effect in (
            ("geodetic_to_cartesian", lambda lat, lon, alt: (lat, lon, alt)),
            ("cartesian_to_geodetic", lambda x, y, z: (x, y, z)),
        ):
            patcher = patch.object(
                CoordinateTransformations, name, side_effect=side_effect
            )
            patcher.start()
            self.addCleanup(patcher.stop)


class HomingSystemTestCase(unittest.TestCase):
    """Base class with a helper to build a HomingSystem with mocked collaborators."""

    def make_system(self, **overrides):
        defaults = dict(
            target_id=1,
            info=TargetInfos.INTERCEPTOR.with_party(Party.BLUE),
            speed=100.0,
            max_dist=10_000.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0) if Point else MagicMock(),
            rcs=ConstantRcsModel(rcs=1.0),
            # combat_range is the projectile's kill radius. Small by default:
            # the swept closest-approach check ends a step on any pass within
            # it, so a large radius would end the geometry tests early.
            # TestGetFiringEffectors sets its own values.
            effector=MagicMock(name="effector", id=42, combat_range=1.0),
            assigned_track_id=99,
            terrain=MagicMock(name="terrain"),
            source_effector=MagicMock(name="source_effector", n_in_flight=1),
            name="TestHomer",
            travelled_dist=0.0,
        )
        defaults.update(overrides)
        system = HomingSystem.model_construct(**defaults)
        # Broadcasting is presumably provided by a base class (Controller);
        # mock it directly so we can assert on it without needing the
        # full Controller machinery.
        system._broadcast_event = MagicMock(name="_broadcast_event")
        return system


class TestOnEvent(HomingSystemTestCase):
    def test_shot_from_own_effector_triggers_suicide(self):
        system = self.make_system()
        system._commit_suicide = MagicMock()
        event = DirectShot.model_construct(
            id=0,
            time=datetime.datetime(2026, 1, 1),
            shooter=MagicMock(id=42),
            target=MagicMock(id=2),
        )
        # Ensure event.shooter.id matches system.effector.id
        system.on_event(event)
        system._commit_suicide.assert_called_once_with(event.time)

    def test_shot_from_other_effector_does_not_trigger_suicide(self):
        system = self.make_system()
        system._commit_suicide = MagicMock()
        event = DirectShot.model_construct(
            id=0,
            time=datetime.datetime(2026, 1, 1),
            shooter=MagicMock(id=999),
            target=MagicMock(id=2),
        )
        system.on_event(event)

        system._commit_suicide.assert_not_called()

    def test_non_shot_event_is_ignored(self):
        system = self.make_system()
        system._commit_suicide = MagicMock()

        system.on_event(object())

        system._commit_suicide.assert_not_called()


class TestCommitSuicide(HomingSystemTestCase):
    def test_broadcasts_kill_event_with_correct_target(self):
        system = self.make_system()
        t = datetime.datetime(2026, 1, 1, 12, 0, 0)

        system._commit_suicide(t)

        self.assertEqual(system._broadcast_event.call_count, 1)
        broadcast_arg = system._broadcast_event.call_args[0][0]
        self.assertIsInstance(broadcast_arg, KillEvent)
        self.assertEqual(broadcast_arg.time, t)
        self.assertEqual(broadcast_arg.target_id, 1)
        self.assertEqual(broadcast_arg.party, Party.BLUE)
        self.assertEqual(broadcast_arg.target_name, "TestHomer")

    def test_decrements_source_effector_in_flight_count(self):
        system = self.make_system()
        self.assertEqual(system.source_effector.n_in_flight, 1)

        system._commit_suicide(datetime.datetime(2026, 1, 1, 12, 0, 0))

        self.assertEqual(system.source_effector.n_in_flight, 0)


class TestGetNextPosition(HomingSystemTestCase):
    def test_out_of_fuel_commits_suicide(self):
        system = self.make_system(max_dist=100.0, travelled_dist=99.0, speed=1.0)
        system._commit_suicide = MagicMock()
        sp = MagicMock(time=datetime.datetime(2026, 1, 1), enemy_targets=[])
        dt = datetime.timedelta(seconds=10)  # seconds_left=1 < dt.seconds=10

        result = system._get_next_position(sp, dt)

        system._commit_suicide.assert_called_once()
        self.assertIsNone(result)

    def test_missing_track_commits_suicide(self):
        system = self.make_system(assigned_track_id=99)
        system._commit_suicide = MagicMock()
        sp = MagicMock(
            time=datetime.datetime(2026, 1, 1),
            enemy_targets=[MagicMock(id=1)],  # no track with id==99
        )
        dt = datetime.timedelta(seconds=1)

        result = system._get_next_position(sp, dt)

        system._commit_suicide.assert_called_once()
        self.assertIsNone(result)

    def test_normal_case_returns_new_point(self):
        # Arrange a stationary track far along the x-axis.
        track = make_track(x=1000.0, y=0.0, z=0.0)
        track.id = 99
        system = self.make_system(assigned_track_id=99, speed=50.0)
        system._commit_suicide = MagicMock()

        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [track]
        dt = datetime.timedelta(seconds=1)

        result = system._get_next_position(sp, dt)

        system._commit_suicide.assert_not_called()
        self.assertIsInstance(result, Point)


class TestGetTargets(HomingSystemTestCase):
    def test_returns_single_target_with_expected_fields(self):
        system = self.make_system(target_id=7, name="Interceptor-1")

        targets = system._get_targets()

        self.assertEqual(len(targets), 1)
        target = targets[0]
        self.assertIsInstance(target, Target)
        self.assertEqual(target.id, 7)
        self.assertEqual(target.name, "Interceptor-1")
        self.assertFalse(target.is_stationary)
        self.assertEqual(target.point, system.point)
        self.assertEqual(target.cross_section_model, system.rcs)
        self.assertEqual(target.velocity, system.velocity)

    def test_velocity_is_zero_before_first_update(self):
        system = self.make_system()

        target = system._get_targets()[0]

        self.assertEqual(target.velocity.as_tuple(), (0.0, 0.0, 0.0))


class TestGetFiringEffectors(HomingSystemTestCase):
    def _sp_with_track(self, track, track_id=99):
        track.id = track_id
        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [track]
        return sp

    def test_no_matching_track_returns_empty(self):
        system = self.make_system(assigned_track_id=99)
        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [MagicMock(id=1)]
        dt = datetime.timedelta(seconds=1)

        result = system._get_firing_effectors(sp, dt)

        self.assertEqual(result, [])

    @patch("theia.simulation.controllers.homing_effector.line_of_sight_distance")
    def test_in_range_with_los_returns_effector_and_point(self, mock_los_distance):
        track = make_track(x=0.0, y=0.0, z=0.0)
        system = self.make_system(assigned_track_id=99)
        system.effector.combat_range = 5000.0
        system.terrain.has_line_of_sight.return_value = True
        mock_los_distance.return_value = 1000.0  # within combat_range
        sp = self._sp_with_track(track)
        dt = datetime.timedelta(seconds=1)

        result = system._get_firing_effectors(sp, dt)

        self.assertEqual(len(result), 1)
        effector, point = result[0]
        self.assertEqual(effector, system.effector)
        self.assertEqual(system.effector.point, system.point)

    @patch("theia.simulation.controllers.homing_effector.line_of_sight_distance")
    def test_out_of_range_returns_empty(self, mock_los_distance):
        track = make_track()
        system = self.make_system(assigned_track_id=99)
        system.effector.combat_range = 100.0
        mock_los_distance.return_value = 5000.0  # beyond combat_range
        sp = self._sp_with_track(track)
        dt = datetime.timedelta(seconds=1)

        result = system._get_firing_effectors(sp, dt)

        self.assertEqual(result, [])

    @patch("theia.simulation.controllers.homing_effector.line_of_sight_distance")
    def test_in_range_but_no_los_returns_empty(self, mock_los_distance):
        track = make_track()
        system = self.make_system(assigned_track_id=99)
        system.effector.combat_range = 5000.0
        system.terrain.has_line_of_sight.return_value = False
        mock_los_distance.return_value = 1000.0
        sp = self._sp_with_track(track)
        dt = datetime.timedelta(seconds=1)

        with patch.object(
            CoordinateTransformations,
            "cartesian_to_geodetic",
            return_value=(1.0, 2.0, 3.0),
        ):
            result = system._get_firing_effectors(sp, dt)

        self.assertEqual(result, [])


class TestUpdate(HomingSystemTestCase):
    def test_update_sets_point_targets_and_firing_effectors(self):
        system = self.make_system()
        new_point = Point(lat=12, lon=34, alt=56)
        targets = [Target.model_construct(name="target")]
        firing_effectors = [
            (DirectFireEffector.model_construct(), Point.model_construct()),
        ]

        system._get_next_position = MagicMock(return_value=new_point)
        system._get_targets = MagicMock(return_value=targets)
        system._get_firing_effectors = MagicMock(return_value=firing_effectors)

        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        dt = datetime.timedelta(seconds=1)

        system.update(sp, dt)

        self.assertEqual(system.point, new_point)
        self.assertEqual(system.targets, targets)
        self.assertEqual(system.firing_effectors, firing_effectors)
        system._get_next_position.assert_called_once_with(sp, dt)
        system._get_targets.assert_called_once_with()
        system._get_firing_effectors.assert_called_once_with(sp, dt)

    def test_update_advances_travelled_dist_by_actual_distance_moved(self):
        # Target is 5 units away; at speed=10 over dt=1s the interceptor
        # could cover 10 units, but must stop exactly on the target (5
        # units) rather than overshoot. travelled_dist must reflect the
        # actual distance moved (5), not the nominal dt * speed (10).
        with (
            patch.object(
                CoordinateTransformations,
                "geodetic_to_cartesian",
                side_effect=lambda lat, lon, alt: (lat, lon, alt),
            ),
            patch.object(
                CoordinateTransformations,
                "cartesian_to_geodetic",
                side_effect=lambda x, y, z: (x, y, z),
            ),
        ):
            track = make_track(x=5.0, y=0.0, z=0.0)
            track.id = 99
            system = self.make_system(
                assigned_track_id=99,
                speed=10.0,
                max_dist=1000.0,
                travelled_dist=0.0,
                point=Point(lat=0.0, lon=0.0, alt=0.0),
            )
            system._get_firing_effectors = MagicMock(return_value=[])
            sp = MagicMock(time=datetime.datetime(2026, 1, 1))
            sp.enemy_targets = [track]
            dt = datetime.timedelta(seconds=1)

            system.update(sp, dt)

        self.assertAlmostEqual(system.travelled_dist, 5.0)

    def test_update_sets_velocity_along_snap_leg_at_full_speed(self):
        # Same geometry as above, but over dt=2s: the interceptor stops on
        # the target 5 units away. Its velocity is the instantaneous
        # velocity, i. e. the full speed (10) along the last leg (+x), not
        # the displacement divided by dt (2.5). The reported target carries
        # that velocity.
        with (
            patch.object(
                CoordinateTransformations,
                "geodetic_to_cartesian",
                side_effect=lambda lat, lon, alt: (lat, lon, alt),
            ),
            patch.object(
                CoordinateTransformations,
                "cartesian_to_geodetic",
                side_effect=lambda x, y, z: (x, y, z),
            ),
        ):
            track = make_track(x=5.0, y=0.0, z=0.0)
            track.id = 99
            system = self.make_system(
                assigned_track_id=99,
                speed=10.0,
                max_dist=1000.0,
                travelled_dist=0.0,
                point=Point(lat=0.0, lon=0.0, alt=0.0),
            )
            system._get_firing_effectors = MagicMock(return_value=[])
            sp = MagicMock(time=datetime.datetime(2026, 1, 1))
            sp.enemy_targets = [track]
            dt = datetime.timedelta(seconds=2)

            system.update(sp, dt)

        expected = (10.0, 0.0, 0.0)
        for actual, value in zip(system.velocity.as_tuple(), expected, strict=True):
            self.assertAlmostEqual(actual, value)
        self.assertEqual(system.targets[0].velocity, system.velocity)


class TestGetNextPositionGeometry(IdentityCoordinatesMixin, HomingSystemTestCase):
    """
    Tests to verify closest-point-of-approach and overshoot-avoidance behavior.

    We patch CoordinateTransformations to an identity mapping so we can reason
    about positions as plain (x, y, z) tuples instead of real geodetic math.
    """

    def test_reaches_stationary_target_within_range(self):
        # Target is 5 units away, well within reach at speed=10 over up to
        # 100 seconds. Expect the system to land exactly on the target,
        # not fly past it.
        track = make_track(x=5.0, y=0.0, z=0.0)
        track.id = 99
        system = self.make_system(
            assigned_track_id=99,
            speed=10.0,
            max_dist=1000.0,
            travelled_dist=0.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [track]
        dt = datetime.timedelta(seconds=1)

        result = system._get_next_position(sp, dt)

        self.assertIsInstance(result, Point)
        self.assertAlmostEqual(result.lat, 5.0, places=3)
        self.assertAlmostEqual(result.lon, 0.0, places=3)
        self.assertAlmostEqual(result.alt, 0.0, places=3)

    def test_does_not_overshoot_unreachable_target(self):
        # Target is 1000 units away. At speed=10 with only 2 seconds of
        # "seconds_left" budget, the system can travel at most 20 units.
        # It must move the full 20 units toward the target and stop there
        # -- not overshoot, and not fall short of its own max reach.
        track = make_track(x=1000.0, y=0.0, z=0.0)
        track.id = 99
        system = self.make_system(
            assigned_track_id=99,
            speed=10.0,
            max_dist=20.0,  # seconds_left = (20 - 0) / 10 = 2s
            travelled_dist=0.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [track]
        dt = datetime.timedelta(
            seconds=1
        )  # seconds_left(2) >= dt.seconds(1), no suicide

        result = system._get_next_position(sp, dt)

        distance_travelled = math.sqrt(result.lat**2 + result.lon**2 + result.alt**2)
        distance_to_target = math.sqrt(
            (1000.0 - result.lat) ** 2 + result.lon**2 + result.alt**2
        )

        # Travelled (close to) the full reachable distance and did not
        # pass the target.
        self.assertAlmostEqual(distance_travelled, 10.0)
        self.assertAlmostEqual(distance_to_target, 990.0)
        self.assertAlmostEqual(
            distance_travelled + distance_to_target,
            1000.0,
        )

    def test_leads_a_moving_target_rather_than_chasing_current_position(self):
        dt = datetime.timedelta(seconds=1)

        # Target moving away in +x at 20 units/s, starting 100 units out.
        # If the system merely aimed at the target's *current* position each
        # tick it would fall further behind. With enough speed/time budget it
        # should instead solve for a future intercept point.
        def ground_truth(t):
            # t is an absolute datetime; convert to elapsed seconds from
            # situational_picture.time for a simple linear model.
            elapsed = (t - datetime.datetime(2026, 1, 1)).seconds
            x = 100.0 + 20.0 * elapsed
            return (x, 20.0, 0.0, 0.0, 0.0, 0.0)

        ground_truth.id = 99
        system = self.make_system(
            assigned_track_id=99,
            speed=50.0,  # faster than the target
            max_dist=100_000.0,  # plenty of fuel budget
            travelled_dist=0.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        sp = MagicMock(time=datetime.datetime(2026, 1, 1))
        sp.enemy_targets = [ground_truth]

        for _ in range(3):
            result = system._get_next_position(sp, dt)
            system.point = result
            self.assertIsNotNone(result)
            px, py, pz = CoordinateTransformations.geodetic_to_cartesian(
                result.lat,
                result.lon,
                result.alt,
            )
            x, vx, y, vy, z, vz = ground_truth(sp.time + dt)
            d2 = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
            self.assertGreater(d2, 0)
            sp.time += dt

        result = system._get_next_position(sp, dt)
        self.assertIsNotNone(result)
        system.point = result
        px, py, pz = CoordinateTransformations.geodetic_to_cartesian(
            result.lat,
            result.lon,
            result.alt,
        )
        x, vx, y, vy, z, vz = ground_truth(sp.time + dt)
        d2 = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
        self.assertAlmostEqual(d2, 0)


CROSSING_TARGET_START = (6000.0, -2000.0, 0.0)
CROSSING_TARGET_VELOCITY = (0.0, 150.0, 0.0)
CROSSING_COLLISION_TIME = (
    -600_000.0 + math.sqrt(600_000.0**2 + 4 * 67_500.0 * 4e7)
) / (2 * 67_500.0)
"""
Collision-course intercept time [s] (~20.301 s) of a 300 m/s missile launched
from the origin at the crossing target (p0 = (6000, -2000, 0),
v = (0, 150, 0)): the time t at which the target's distance equals the
missile's reach, |p0 + v t| = 300 t.

Squaring both sides and expanding:
    6000^2 + (-2000 + 150 t)^2 = (300 t)^2
    36e6 + 4e6 - 600000 t + 22500 t^2 = 90000 t^2
    67500 t^2 + 600000 t - 4e7 = 0
(This is ``intercept_time``'s a t^2 + b t + c = 0 multiplied by -1.) The
missile is faster than the target, so the roots have opposite signs (their
product is -4e7 / 67500 < 0) and the positive one is the intercept:
    t = (-600000 + sqrt(600000^2 + 4 * 67500 * 4e7)) / (2 * 67500)
      = (-600000 + sqrt(1.116e13)) / 135000 ~ 20.301 s.

Predicted intercept point: (6000, -2000 + 150 t, 0) ~ (6000, 1045, 0), at
300 t ~ 6090 m from the origin, i. e. ~9.9 deg to +y of the x-axis
(``CROSSING_COLLISION_DIRECTION``). The initial line of sight points ~18.4 deg
to -y, so a pursuit heading (``CROSSING_LOS_VELOCITY``) is ~28.3 deg off the
collision course.

Hits happen only at step boundaries (dt = 1 s), so the earliest possible hit
in the flight tests is at ceil(20.301) = 21 s.
"""
CROSSING_COLLISION_DIRECTION = (
    6000.0 / (300.0 * CROSSING_COLLISION_TIME),
    (-2000.0 + 150.0 * CROSSING_COLLISION_TIME) / (300.0 * CROSSING_COLLISION_TIME),
    0.0,
)
"""Unit vector from the origin to the predicted intercept point."""
CROSSING_LOS_VELOCITY = (
    300.0 * 6000.0 / math.hypot(6000.0, -2000.0),
    300.0 * -2000.0 / math.hypot(6000.0, -2000.0),
    0.0,
)
"""300 m/s along the initial line of sight, i. e. a pursuit heading."""
TYPICAL_KILL_RADIUS = 100.0
"""
Kill radius [m] of a typical interceptor (``combat_range`` of the projectile's
effector in the scenarios). Errors well below it do not change hit or miss.
"""


class TestProportionalNavigationFlight(IdentityCoordinatesMixin, HomingSystemTestCase):
    """
    Closed-loop flights under proportional navigation.

    Positions are plain (x, y, z) [m] thanks to the identity coordinate patch.
    Engagement is disabled (``_get_firing_effectors`` returns nothing), so a
    flight ends when the missile is within ``hit_threshold`` of the target at
    a step boundary, commits suicide, or ``t_max`` is reached.
    """

    def fly(self, system, track, dt=1.0, t_max=60.0, hit_threshold=1.0):
        """
        Returns
        -------
        list[dict]
            One record per completed step with the keys ``t`` (seconds since
            EPOCH at the end of the step), ``position``, ``velocity``,
            ``distance`` (to the target at ``t``), ``los_rate`` (|omega| at
            ``t``) and ``travelled`` (distance flown during the step).
        """
        system._get_firing_effectors = MagicMock(return_value=[])
        system._commit_suicide = MagicMock()
        sp = MagicMock()
        sp.enemy_targets = [track]
        step = datetime.timedelta(seconds=dt)
        records = []
        t = 0.0
        while t < t_max - 1e-9:
            sp.time = EPOCH + datetime.timedelta(seconds=t)
            travelled_before = system.travelled_dist
            system.update(sp, step)
            if system._commit_suicide.called:
                break
            t += dt
            now = EPOCH + datetime.timedelta(seconds=t)
            position = _point_xyz(system.point)
            velocity = system.velocity.as_tuple()
            r = _sub(track_position(track, now), position)
            v = _sub(track_velocity(track, now), velocity)
            distance = _norm(r)
            records.append(
                dict(
                    t=t,
                    position=position,
                    velocity=velocity,
                    distance=distance,
                    los_rate=_norm(_cross(r, v)) / distance**2 if distance else 0.0,
                    travelled=system.travelled_dist - travelled_before,
                )
            )
            if distance <= hit_threshold:
                break
        return records

    def make_crossing_flight(self, **overrides):
        """
        Missile at the origin, already flying along the initial line of sight
        (a pursuit heading), i. e. with a heading error of ~28 deg that PN has
        to remove. Pass ``velocity=Velocity(vx=0, vy=0, vz=0)`` to test the
        launch instead.
        """
        track = make_linear_track(CROSSING_TARGET_START, CROSSING_TARGET_VELOCITY)
        params = dict(
            speed=300.0,
            max_dist=100_000.0,
            guidance=ProportionalNavigation(gain=4.0),
            # Explicit, so changing the default does not change these flights.
            guidance_period=0.05,
            velocity=Velocity(
                vx=CROSSING_LOS_VELOCITY[0],
                vy=CROSSING_LOS_VELOCITY[1],
                vz=CROSSING_LOS_VELOCITY[2],
            ),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        params.update(overrides)
        return self.make_system(**params), track

    def assertVectorAlmostEqual(self, actual, expected, places=6):
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            self.assertAlmostEqual(
                a, e, places=places, msg=f"component {i}: {actual} != {expected}"
            )

    def test_launch_heading_at_stationary_target(self):
        # Zero velocity before the first update; stationary target 5000 m
        # away along (0.6, 0.8, 0): the predicted intercept point is the
        # target itself. Static target => no LOS rotation.
        track = make_linear_track((3000.0, 4000.0, 0.0), (0.0, 0.0, 0.0))
        system = self.make_system(speed=100.0, point=Point(lat=0.0, lon=0.0, alt=0.0))

        records = self.fly(system, track, t_max=1.0)

        self.assertVectorAlmostEqual(records[0]["position"], (60.0, 80.0, 0.0))
        self.assertVectorAlmostEqual(records[0]["velocity"], (60.0, 80.0, 0.0))

    def test_launch_heading_points_at_predicted_intercept_point(self):
        # Target at (8000, 0, 0) moving (0, 60, 0); missile speed 100:
        # 8000^2 + (60 t)^2 = (100 t)^2  =>  t = 100 s, intercept point
        # (8000, 6000, 0), heading (0.8, 0.6, 0) -- not the LOS (1, 0, 0).
        # On the collision course PN commands nothing, so the first step is
        # straight.
        track = make_linear_track((8000.0, 0.0, 0.0), (0.0, 60.0, 0.0))
        system = self.make_system(speed=100.0, point=Point(lat=0.0, lon=0.0, alt=0.0))

        records = self.fly(system, track, t_max=1.0)

        self.assertVectorAlmostEqual(records[0]["position"], (80.0, 60.0, 0.0))
        self.assertVectorAlmostEqual(records[0]["velocity"], (80.0, 60.0, 0.0))

    def test_launch_heading_falls_back_to_line_of_sight(self):
        # Target at (3000, 4000, 0) receding along the LOS at 500 m/s, faster
        # than the missile (100 m/s): no intercept point exists, so the
        # missile launches along the LOS (0.6, 0.8, 0). Relative motion stays
        # along the LOS => no LOS rotation, the first step is straight.
        track = make_linear_track((3000.0, 4000.0, 0.0), (300.0, 400.0, 0.0))
        system = self.make_system(speed=100.0, point=Point(lat=0.0, lon=0.0, alt=0.0))

        records = self.fly(system, track, t_max=1.0)

        self.assertVectorAlmostEqual(records[0]["position"], (60.0, 80.0, 0.0))
        self.assertVectorAlmostEqual(records[0]["velocity"], (60.0, 80.0, 0.0))

    def test_collision_course_flies_straight(self):
        # Constant bearing: both reach (1000, 0, 0) at t = 10 s.
        track = make_linear_track((1000.0, -1000.0, 0.0), (0.0, 100.0, 0.0))
        system = self.make_system(
            speed=100.0,
            guidance=ProportionalNavigation(gain=4.0),
            velocity=Velocity(vx=100.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )

        records = self.fly(system, track, t_max=5.0)

        self.assertEqual(len(records), 5)
        for k, record in enumerate(records, start=1):
            self.assertVectorAlmostEqual(
                record["position"], (100.0 * k, 0.0, 0.0), places=4
            )
            self.assertVectorAlmostEqual(
                record["velocity"], (100.0, 0.0, 0.0), places=4
            )

    def test_speed_is_constant(self):
        system, track = self.make_crossing_flight()

        records = self.fly(system, track)

        # The last step is the terminal snap, which may be shorter.
        previous = (0.0, 0.0, 0.0)
        for record in records[:-1]:
            self.assertAlmostEqual(_norm(record["velocity"]), 300.0, places=6)
            # Fuel is counted as the chord between successive step positions
            # (see "Design decisions" in doc/source/concepts/homing_system.rst).
            self.assertAlmostEqual(
                record["travelled"],
                _norm(_sub(record["position"], previous)),
                places=6,
            )
            previous = record["position"]

    def test_launch_on_collision_course_intercepts_crossing_target(self):
        # Launched at the predicted intercept point, the missile is on the
        # collision course from the start: PN commands nothing and the
        # missile flies straight along it until the terminal snap.
        system, track = self.make_crossing_flight(
            velocity=Velocity(vx=0.0, vy=0.0, vz=0.0)
        )

        records = self.fly(system, track)

        expected_velocity = tuple(300.0 * u for u in CROSSING_COLLISION_DIRECTION)
        for k, record in enumerate(records[:-1], start=1):
            self.assertVectorAlmostEqual(
                record["position"],
                tuple(300.0 * k * u for u in CROSSING_COLLISION_DIRECTION),
                places=4,
            )
            self.assertVectorAlmostEqual(
                record["velocity"], expected_velocity, places=4
            )
        last = records[-1]
        # Constant-velocity target: the linear extrapolation is exact, so the
        # terminal snap lands exactly on the target.
        self.assertAlmostEqual(last["distance"], 0.0, places=6)
        # The collision course takes CROSSING_COLLISION_TIME (~20.3 s); hits
        # happen only at step boundaries, so the first possible hit is at 21 s.
        self.assertEqual(last["t"], math.ceil(CROSSING_COLLISION_TIME))

    def test_removes_launch_heading_error(self):
        # Starting on a pursuit heading (along the LOS), ~28 deg off the
        # collision course.
        system, track = self.make_crossing_flight()

        records = self.fly(system, track)

        last = records[-1]
        # Constant-velocity target: the linear extrapolation is exact, so the
        # terminal snap lands exactly on the target.
        self.assertAlmostEqual(last["distance"], 0.0, places=6)
        # Hit time: bounded below by the collision course and above by pure
        # pursuit, the guidance without the lead that removes the heading
        # error.
        # - Lower bound: no path reaches the target before
        #   CROSSING_COLLISION_TIME = 20.3 s, and the snap lands on the target
        #   at the end of a step, so the first possible hit is at 21 s.
        # - Upper bound: a pursuer of speed V that always points at the target
        #   of constant velocity (speed U) captures it at the closed-form time
        #       T = (V r0 + U s0) / (V^2 - U^2).
        #   Derivation: r = distance, s = target - pursuer position along the
        #   target velocity, phi = angle between target velocity and LOS
        #   (so s = r cos(phi)). The pursuer's velocity is along the LOS, so
        #       r' = U cos(phi) - V,
        #       r phi' = -U sin(phi)        (only the target moves across),
        #       s' = r' cos(phi) - r sin(phi) phi' = U - V cos(phi).
        #   Hence V r' + U s' = V U cos(phi) - V^2 + U^2 - U V cos(phi)
        #   = U^2 - V^2, a constant. Integrate from 0 to T, with r = s = 0 at
        #   the capture: -(V r0 + U s0) = -(V^2 - U^2) T.
        #   Here V = 300, U = 150, r0 = |(6000, -2000)| = 6324.6 and
        #   s0 = (6000, -2000) . (0, 1) = -2000, so
        #   T = (300 * 6324.6 - 150 * 2000) / (300^2 - 150^2)
        #     = 1,597,367 / 67,500 = 23.66 s.
        #   Pure pursuit would thus be recorded no earlier than the step
        #   boundary at 24 s; PN, which leads the target, must be faster.
        speed = 300.0
        target_speed = _norm(CROSSING_TARGET_VELOCITY)
        s0 = _dot(CROSSING_TARGET_START, CROSSING_TARGET_VELOCITY) / target_speed
        pursuit_time = (speed * _norm(CROSSING_TARGET_START) + target_speed * s0) / (
            speed**2 - target_speed**2
        )
        self.assertGreaterEqual(last["t"], math.ceil(CROSSING_COLLISION_TIME))
        self.assertLess(last["t"], pursuit_time)
        # The distance flown (sum of step chords incl. the snap leg) exceeds
        # the straight line from the origin to the hit point, by the triangle
        # inequality (equality only for a straight path). The missile starts
        # heading 18.4 deg to -y of the x axis (atan(2000 / 6000), the LOS)
        # while the hit point lies 10.8 deg to +y (atan(1150 / 6000)), so it
        # cannot fly straight.
        self.assertGreater(system.travelled_dist, _norm(last["position"]))

    def test_line_of_sight_rate_decays(self):
        # PN drives the LOS rate to zero from the very first step. Derivation
        # for a target of constant velocity:
        #
        # Symbols: r = |R|, R = target - missile, e = R / r, lambda = LOS
        # angle, gamma = missile heading, phi = gamma - lambda (angle between
        # velocity and LOS), V, U = missile, target speed, N = gain,
        # u_r = v_T . e (|u_r| <= U).
        #
        # 1. R'' = a_T - a_M = -a_M. With R = r e, R' = r' e + r lambda' e_perp:
        #        R'' = (...) e + (2 r' lambda' + r lambda'') e_perp,
        #    so r lambda'' = -2 r' lambda' - a_M . e_perp.
        # 2. a_M = N (omega x V_M) with omega = lambda' z: magnitude
        #    N V lambda', perpendicular to the velocity, so
        #    a_M . e_perp = N V lambda' cos(phi) and gamma' = N lambda'.
        # 3. r' = (v_T - v_M) . e = u_r - V cos(phi). Hence
        #        r lambda'' = -c lambda',
        #        c = 2 r' + N V cos(phi) = (N - 2) V cos(phi) + 2 u_r.
        #    If c > 0, |lambda'| decreases strictly (and keeps its sign).
        # 4. c >= (N - 2) V cos(phi) - 2 U > 0  <=>  cos(phi) > 2 U / ((N - 2) V).
        #    Here 2 * 150 / (2 * 300) = 0.5: phi < 60 deg is sufficient.
        # 5. phi stays below 60 deg: phi' = gamma' - lambda' = (N - 1) lambda'
        #    and lambda' > 0 (R x V_r > 0 at the start), so phi grows
        #    monotonically from phi_0 = 0 (pursuit start) to its value at the
        #    interception, where lambda' = 0: the collision triangle
        #    V sin(phi_c) = U cos(lambda_f) <= U, i.e. phi_c <= asin(U / V)
        #    = 30 deg < 60 deg.
        # So |omega| decreases from the start, and the first sample at t = 1 s
        # lies below the initial rate. At t = 0 the missile flies along R0, so
        # R0 x V_r0 = R0 x v_T = 6000 * 150 and |R0|^2 = 6000^2 + 2000^2:
        #     omega_0 = 900,000 / 40,000,000 = 0.0225 rad/s.
        # (The implementation is first order in the guidance period 0.05 s,
        # well below the 1 s sample spacing, so the decay carries over to the
        # samples.)
        system, track = self.make_crossing_flight()

        records = self.fly(system, track)

        # The last record is the terminal snap onto the target: distance 0,
        # LOS rate undefined (reported as 0), so it is left out.
        self.assertAlmostEqual(records[-1]["distance"], 0.0, places=6)
        rates = [record["los_rate"] for record in records[:-1]]
        # At least ceil(CROSSING_COLLISION_TIME) = 21 steps, the last one the
        # snap: t = 1, ..., 20 s remain.
        self.assertGreaterEqual(len(rates), 20)
        initial_rate = 6000.0 * 150.0 / (6000.0**2 + 2000.0**2)
        self.assertLess(rates[0], initial_rate)
        for earlier, later in zip(rates, rates[1:]):
            self.assertLess(later, earlier)

    def test_leads_the_line_of_sight(self):
        # The target moves to +y. A pursuing missile would point along the
        # LOS; a PN missile points ahead of it, towards +y.
        system, track = self.make_crossing_flight()

        records = self.fly(system, track, t_max=5.0)

        record = records[-1]
        self.assertEqual(record["t"], 5.0)
        los = _sub(
            track_position(track, EPOCH + datetime.timedelta(seconds=5)),
            record["position"],
        )
        self.assertGreater(_cross(los, record["velocity"])[2], 0.0)

    def test_intercepts_maneuvering_target(self):
        # Target on a circle (centre (5000, 0), radius rho = 2000 m, speed
        # v = 100 m/s, starting at (7000, 0)); missile at the origin, speed
        # V = 300 m/s.
        #
        # Kill radius: within a step the target is extrapolated linearly. The
        # terminal snap lands exactly on the extrapolated point, so right
        # after it the distance to the target is the extrapolation error over
        # dt = 1 s. Turning by theta = v dt / rho = 0.05 rad, the circle
        # point is at rho (cos(theta), sin(theta)) from the centre and the
        # tangent line at (rho, rho theta):
        #     e = rho sqrt((1 - cos(theta))^2 + (theta - sin(theta))^2)
        #       ~ rho theta^2 / 2 = v^2 dt^2 / (2 rho) = 2.5 m  (exact 2.4998).
        # A kill radius below e could never be met by the snap; take 2 e.
        #
        # Time window:
        # - Lower: the nearest point of the circle is 5000 - 2000 = 3000 m
        #   away, so no hit before 3000 / 300 = 10 s.
        # - Upper (a requirement, not a theorem for PN): a pursuer that always
        #   points at the target has r' = u_r - V <= U - V for ANY target
        #   motion with speed <= U, hence r(t) <= r0 - (V - U) t and capture
        #   by t = r0 / (V - U) = 7000 / (300 - 100) = 35 s. PN must not be
        #   slower than this guarantee of pure pursuit.
        track = make_circular_track((5000.0, 0.0, 0.0), 2000.0, 100.0)
        system = self.make_system(
            speed=300.0,
            max_dist=100_000.0,
            guidance=ProportionalNavigation(gain=4.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        theta = 100.0 * 1.0 / 2000.0
        extrapolation_error = 2000.0 * math.hypot(
            1.0 - math.cos(theta), theta - math.sin(theta)
        )
        kill_radius = 2.0 * extrapolation_error
        latest_hit = 7000.0 / (300.0 - 100.0)
        earliest_hit = (5000.0 - 2000.0) / 300.0

        records = self.fly(system, track, t_max=latest_hit, hit_threshold=kill_radius)

        self.assertLessEqual(records[-1]["distance"], kill_radius)
        self.assertGreaterEqual(records[-1]["t"], earliest_hit)

    def test_zero_gain_flies_straight(self):
        system, track = self.make_crossing_flight(
            guidance=ProportionalNavigation(gain=0.0),
            velocity=Velocity(vx=300.0, vy=0.0, vz=0.0),
        )

        records = self.fly(system, track, t_max=5.0)

        self.assertVectorAlmostEqual(records[-1]["velocity"], (300.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(records[-1]["position"], (1500.0, 0.0, 0.0))

    def test_flies_the_injected_guidance_law(self):
        # Constant turn rate Omega = pi / 2 at V = 100 m/s: after 1 s a
        # quarter circle of radius V / Omega = 200 / pi,
        #     p = (200 / pi, 200 / pi, 0), v = (0, 100, 0).
        # The target is far away and stationary (no snap, no pass).
        track = make_linear_track((1e6, 1e6, 0.0), (0.0, 0.0, 0.0))
        system = self.make_system(
            speed=100.0,
            guidance=ConstantTurnRate(rate=math.pi / 2),
            velocity=Velocity(vx=100.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )

        records = self.fly(system, track, t_max=1.0)

        self.assertVectorAlmostEqual(
            records[0]["position"], (200 / math.pi, 200 / math.pi, 0.0)
        )
        self.assertVectorAlmostEqual(records[0]["velocity"], (0.0, 100.0, 0.0))

    def position_after_10_s(self, guidance_period):
        """Position [m] on the crossing flight after 10 s (before any hit)."""
        system, track = self.make_crossing_flight(guidance_period=guidance_period)
        records = self.fly(system, track, t_max=10.0)
        self.assertEqual(records[-1]["t"], 10.0)
        return records[-1]["position"]

    def test_guidance_period_converges_at_first_order(self):
        # The guidance command is held constant during each sub-step, so the
        # method is first order: halving the guidance period halves the
        # error, and the differences between successive halvings shrink by
        # a factor of 2. An error that does not shrink with the
        # guidance period, e.g. a sub-step evaluating the target at the
        # wrong time, breaks the ratio. Two consecutive ratios rule out a
        # single ratio of 2 by coincidence (e.g. error terms cancelling at
        # one step size) and show the method is in its first-order regime.
        periods = (0.05, 0.025, 0.0125, 0.00625)
        positions = [self.position_after_10_s(period) for period in periods]
        differences = [
            _norm(_sub(coarse, fine)) for coarse, fine in zip(positions, positions[1:])
        ]
        for difference in differences:
            self.assertGreater(
                difference, 0.0, "guidance_period has no effect on the flight"
            )

        for coarser, finer in zip(differences, differences[1:]):
            self.assertAlmostEqual(coarser / finer, 2.0, places=2)

    def test_default_guidance_period_error_is_negligible(self):
        # Error of the default guidance period against the exact (h -> 0)
        # solution, estimated by Richardson extrapolation [1, 2]: for a
        # method of order k, error(h) ~ C h^k, so
        #     error(h) ~ 2^k / (2^k - 1) * |p(h) - p(h / 2)|,
        # which for this first-order method (k = 1, see
        # test_guidance_period_converges_at_first_order) is
        #     error(h) ~ 2 * |p(h) - p(h / 2)|.
        # It must be small against a typical kill radius, so that the choice
        # of guidance period does not decide hit or miss. Requirement: below
        # 2 % of the kill radius, i.e. 2 m of 100 m.
        #
        # [1] L. F. Richardson, "The approximate arithmetical solution by
        #     finite differences of physical problems involving differential
        #     equations, with an application to the stresses in a masonry
        #     dam", Philosophical Transactions of the Royal Society of London,
        #     Series A, 210 (1911), pp. 307-357, doi:10.1098/rsta.1911.0009.
        # [2] L. F. Richardson and J. A. Gaunt, "The deferred approach to the
        #     limit", Philosophical Transactions of the Royal Society of
        #     London, Series A, 226 (1927), pp. 299-349,
        #     doi:10.1098/rsta.1927.0008.
        default = HomingSystem.model_fields["guidance_period"].default
        p_default = self.position_after_10_s(default)
        p_half = self.position_after_10_s(default / 2)

        default_error = 2 * _norm(_sub(p_default, p_half))

        self.assertLess(default_error, 0.02 * TYPICAL_KILL_RADIUS)

    def test_fractional_time_step(self):
        # Regression: dt.seconds truncates 0.5 s to 0.
        track = make_linear_track((1000.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        system = self.make_system(speed=100.0, point=Point(lat=0.0, lon=0.0, alt=0.0))

        records = self.fly(system, track, dt=0.5, t_max=0.5)

        self.assertVectorAlmostEqual(records[0]["position"], (50.0, 0.0, 0.0))
        self.assertAlmostEqual(system.travelled_dist, 50.0)

    def test_fractional_time_step_out_of_fuel(self):
        # 40 m of fuel left, but a 0.5 s step at 100 m/s needs 50 m.
        track = make_linear_track((1000.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        system = self.make_system(
            speed=100.0,
            max_dist=40.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )

        records = self.fly(system, track, dt=0.5, t_max=0.5)

        self.assertEqual(records, [])
        system._commit_suicide.assert_called_once()

    def test_snaps_onto_moving_target(self):
        # The target's position at t + dt, (50, 0, 0), is within reach
        # (100 m): the missile lands exactly on it, at full speed along
        # the last leg.
        track = make_linear_track((50.0, -30.0, 0.0), (0.0, 30.0, 0.0))
        system = self.make_system(
            speed=100.0,
            velocity=Velocity(vx=100.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )

        records = self.fly(system, track, t_max=1.0)

        self.assertVectorAlmostEqual(records[0]["position"], (50.0, 0.0, 0.0))
        self.assertVectorAlmostEqual(records[0]["velocity"], (100.0, 0.0, 0.0))
        self.assertAlmostEqual(system.travelled_dist, 50.0)

    def test_faster_receding_target_runs_missile_out_of_fuel(self):
        track = make_linear_track((1000.0, 0.0, 0.0), (200.0, 0.0, 0.0))
        system = self.make_system(
            speed=100.0,
            max_dist=1000.0,
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )

        records = self.fly(system, track, t_max=30.0)

        # Exactly 10 full steps (1000 m of fuel at 100 m per step), then
        # suicide before the 11th. No hit: fly() would have stopped there,
        # and no suicide would have followed.
        system._commit_suicide.assert_called_once()
        self.assertEqual(len(records), 10)
        self.assertAlmostEqual(system.travelled_dist, 1000.0)
        # The target recedes at twice the missile's speed: the gap grows from
        # 1000 m by 100 m per step, to 2000 m.
        self.assertAlmostEqual(records[-1]["distance"], 2000.0)

    # Near misses with a fast crossing target.
    #
    # A pass close to the target *within* a step is invisible at the step
    # boundaries, where engagements are resolved. Against a target slower
    # than the missile the terminal snap at step start usually catches it;
    # against a fast one it cannot. Geometry of both tests:
    # - Missile at the origin flying (300, 0, 0): at x = 150 m at t = 0.5 s.
    # - Target crossing at 2000 m/s in +y from (150, y0, 0), i.e. at
    #   (150, y0 + 1000, 0) at t = 0.5 s, mid-step.
    # - No snap: at step start, the target's position at t = 1 s is
    #   ~1000 m away, beyond the 300 m reach.
    # - Before the pass the two are almost on a collision course, so the
    #   missile flies nearly straight into it.
    # Relative speed ~2000 m/s, i.e. ~100 m per 0.05 s sub-step: the pass
    # must be found by the closed-form closest approach between sub-step
    # samples, not by sampling.

    def test_pass_within_kill_radius_mid_step_is_a_hit(self):
        # y0 = -999: nominal 1 m pass at t = 0.5 s. Physically a hit.
        #
        # The missile ends the step riding along with the target at the miss
        # vector, R_T(t + dt) + miss, so the engagement at the next step
        # boundary sees the actual miss distance (the terminal snap is the
        # special case miss = 0). The kill is thus resolved up to dt late and
        # the missile jumps up to |V_T| * dt in its last step (here ~1000 m):
        # hit or miss is right, the when and where only to one step.
        kill_radius = 10.0
        track = make_linear_track((150.0, -999.0, 0.0), (0.0, 2000.0, 0.0))
        system = self.make_system(
            speed=300.0,
            max_dist=100_000.0,
            guidance=ProportionalNavigation(gain=4.0),
            guidance_period=0.05,
            velocity=Velocity(vx=300.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        system.effector.combat_range = kill_radius

        records = self.fly(system, track, t_max=10.0, hit_threshold=kill_radius)

        # Hit after the first step. (The exact miss vector is asserted in
        # test_pass_within_kill_radius_mid_step_miss_vector, where gain 0
        # makes it computable by hand.)
        self.assertEqual(len(records), 1)
        self.assertLess(records[0]["distance"], kill_radius)
        self.assertAlmostEqual(_norm(records[0]["velocity"]), 300.0, places=6)
        # The decided outcome stops the guidance at the pass, so the missile
        # keeps (almost) its launch heading. Without that stop, the command
        # at the closest approach would be huge: omega ~ |V_r| / miss
        # ~ 2000 / 0.15 rad/s. Hand estimate of the heading change up to the
        # pass:
        #
        # Symbols: V, U = missile, target speed; N = navigation gain;
        # h = guidance period; R = target - missile position (the other sign
        # than d0 in the exact test; only |R x V_r| is used, so it does not
        # matter); V_r = d/dt R = (-V, U); w = |V_r|; theta = missile heading;
        # lambda = LOS angle; t* = time of closest approach; d = miss
        # distance; t_a = start of the sub-step that contains t*.
        #
        # 1. Take the missile as flying straight (the true turn is ~0.01 rad,
        #    so this is a small error). Then V_r is constant and
        #    R(t) = R0 + V_r t, hence R x V_r = R0 x V_r =: K is constant
        #    (V_r x V_r = 0). Completing the square in |R|^2:
        #        |R(t)|^2 = w^2 (t - t*)^2 + d^2,
        #        t* = -R0 . V_r / w^2,  d = |K| / w.
        #    (w (t - t*) is the distance along the relative path from its
        #    closest point, d the perpendicular offset.)
        #
        # 2. LOS rate omega = (R x V_r) / |R|^2 = K / |R|^2. The PN command
        #    a = N (omega x V_M) is perpendicular to the velocity, so it only
        #    turns the missile, with heading rate a / V = N |omega| (V
        #    cancels). Since omega = d lambda / dt: d theta = N d lambda.
        #
        # 3. Turn before the last sub-step, t from 0 to t_a:
        #        N * integral |K| dt / (w^2 (t - t*)^2 + d^2)
        #      = N * [atan(w (t - t*) / d)] from 0 to t_a   (w d = |K|, so K
        #                                                    cancels)
        #      ~ N (d / w) (1 / (t* - t_a) - 1 / t*),
        #    using atan(-x) ~ -pi/2 + 1 / x for large x (w t* / d >> 1);
        #    d / w = K / w^2.
        #
        # 4. Last sub-step: the command is evaluated at its start t_a and held
        #    for h (an upper bound: the recorded velocity may be the one at t*,
        #    earlier in that sub-step):
        #        N |omega(t_a)| h = N K h / |R(t_a)|^2.
        #
        # 5. Total = (3) + (4); the bound below is twice that.
        #
        # Numbers: V = 300, U = 2000, N = 4, h = 0.05;
        # R0 = (150, -999), V_r = (-300, 2000), w^2 = 4.09e6, w = 2022.4;
        # K = 150 * 2000 - (-999) * (-300) = 300; d = K / w = 0.1483;
        # t* = (150 * 300 + 999 * 2000) / w^2 = 0.4995 s, inside the
        # sub-step [0.45, 0.50] s, so t_a = 0.45 s and t* - t_a = 0.0495 s.
        # - Before: 4 * (0.1483 / 2022.4) * (1 / 0.0495 - 1 / 0.4995)
        #   = 4 * 7.33e-5 * 18.2 = 0.0053 rad.
        # - Last sub-step: R(0.45) = (15, -99), |R|^2 = 10026,
        #   omega = 300 / 10026 = 0.0299 rad/s; 4 * 0.0299 * 0.05
        #   = 0.0060 rad.
        # Total ~ 0.011 rad (numerical integration of step 3 and 4 agrees:
        # 0.0113); a guidance that kept running would turn by many radians.
        vx, vy, _ = records[0]["velocity"]
        self.assertLess(math.atan2(abs(vy), vx), 0.02)

    def test_pass_within_kill_radius_mid_step_miss_vector(self):
        # Gain 0: the missile flies straight, so the closest approach is
        # closed form (same geometry as the test above, y0 = -999).
        #
        # d0 = missile - target at t = 0 = (-150, 999); relative velocity
        # V_r = (300, -2000); d0 . V_r = -2,043,000; |V_r|^2 = 4,090,000.
        # - Closest approach at t* = 2,043,000 / 4,090,000 = 0.4995 s, inside
        #   the sub-step [0.45, 0.50] s.
        # - Miss vector = d0 - (d0 . V_r / |V_r|^2) V_r
        #     = (-150, 999) + (2,043,000 / 4,090,000) * (300, -2000)
        #     = (-60, -9) / 409 m = (-0.14670, -0.02200),
        #   perpendicular to V_r as it must be: (20, 3) . (3, -20) = 0.
        # - Its length is |d0 x V_r| / |V_r| = 300 / sqrt(4,090,000)
        #   = 3 / sqrt(409) = 0.1483 m.
        # The separation at the sub-step boundaries is only 1.0 m at best
        # (t = 0.5 s: offset (0, -1)). A kill radius of 0.5 m lies between:
        # it is hit by the closed-form closest approach, not by sampling.
        kill_radius = 0.5
        track = make_linear_track((150.0, -999.0, 0.0), (0.0, 2000.0, 0.0))
        system = self.make_system(
            speed=300.0,
            max_dist=100_000.0,
            guidance=ProportionalNavigation(gain=0.0),
            guidance_period=0.05,
            velocity=Velocity(vx=300.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        system.effector.combat_range = kill_radius

        records = self.fly(system, track, t_max=10.0, hit_threshold=kill_radius)

        self.assertEqual(len(records), 1)
        miss = _sub(
            records[0]["position"],
            track_position(track, EPOCH + datetime.timedelta(seconds=1)),
        )
        self.assertVectorAlmostEqual(miss, (-60.0 / 409.0, -9.0 / 409.0, 0.0))
        self.assertAlmostEqual(records[0]["distance"], 3.0 / math.sqrt(409.0))
        self.assertVectorAlmostEqual(records[0]["velocity"], (300.0, 0.0, 0.0))

    def test_survives_close_pass_outside_kill_radius(self):
        # y0 = -990: nominal 10 m pass at t = 0.5 s, meant as a genuine miss
        # with a 0.5 m kill radius (the straight-flight miss d = K / w below
        # is 1.48 m; PN's turning changes it, by an amount not derived here).
        #
        # Order of magnitude of the extreme turn, from the straight-flight
        # model of test_pass_within_kill_radius_mid_step_is_a_hit: R x V_r =
        # K is constant, omega = K / |R|^2, commanded acceleration
        # a = N omega V, turn per sub-step N omega h.
        # With R0 = (150, -990), V_r = (-300, 2000): K = 150 * 2000
        # - (-990)(-300) = 3000, w^2 = 4.09e6, d = K / w = 1.48 m. At the
        # sub-step start t = 0.5 s, R = (0, 10), |R|^2 = 100:
        #     omega = 3000 / 100 = 30 rad/s,
        #     a = 4 * 30 * 300 = 36,000 m/s^2,
        #     turn per sub-step = 4 * 30 * 0.05 = 6 rad.
        # The flown path differs from the straight one by a few metres of
        # the 10 m offset, so the true values are of this order (within a
        # factor ~2), i.e. several rad of turn per sub-step.
        # Physically absurd (there is no turn limit, see "Out of scope" in
        # doc/source/concepts/homing_system.rst), and the missile leaves the
        # pass in an essentially arbitrary direction. Hence only numerical
        # soundness is asserted, not where the missile goes afterwards.
        track = make_linear_track((150.0, -990.0, 0.0), (0.0, 2000.0, 0.0))
        system = self.make_system(
            speed=300.0,
            max_dist=100_000.0,
            guidance=ProportionalNavigation(gain=4.0),
            guidance_period=0.05,
            velocity=Velocity(vx=300.0, vy=0.0, vz=0.0),
            point=Point(lat=0.0, lon=0.0, alt=0.0),
        )
        system.effector.combat_range = 0.5

        # hit_threshold = -1: never stop early, fly all 10 steps.
        records = self.fly(system, track, t_max=10.0, hit_threshold=-1.0)

        # No exception, every position and velocity finite, and the arc
        # integration keeps the speed exact even through the extreme turn.
        self.assertEqual(len(records), 10)
        for record in records:
            for value in record["position"] + record["velocity"]:
                self.assertTrue(math.isfinite(value))
            self.assertAlmostEqual(_norm(record["velocity"]), 300.0, places=6)


class TestHomingSystemValidation(unittest.TestCase):
    def make_kwargs(self, **overrides):
        terrain = DummyTerrain(has_los=True)
        point = Point(lat=47.0, lon=8.0, alt=500.0)
        projectile = DirectFireEffector(
            id=1,
            point=point,
            combat_range=100.0,
            n_attacks_left=1,
            name="",
            terrain=terrain,
            cadence=float("inf"),
        )
        launcher = IndirectFireEffector(
            id=2,
            point=point,
            combat_range=100_000.0,
            n_attacks_left=1,
            name="",
            projectile=projectile,
            projectile_speed=300.0,
            projectile_max_dist=50_000.0,
            projectile_info=TargetInfos.INTERCEPTOR.with_party(Party.BLUE),
            projectile_rcs=ConstantRcsModel(rcs=0.1),
            cadence=float("inf"),
        )
        kwargs = dict(
            target_id=3,
            info=TargetInfos.INTERCEPTOR.with_party(Party.BLUE),
            speed=300.0,
            max_dist=50_000.0,
            point=point,
            rcs=ConstantRcsModel(rcs=0.1),
            effector=projectile,
            assigned_track_id="99",
            terrain=terrain,
            source_effector=launcher,
        )
        kwargs.update(overrides)
        return kwargs

    def test_defaults(self):
        system = HomingSystem(**self.make_kwargs())

        self.assertEqual(system.guidance, ProportionalNavigation(gain=4.0))
        self.assertEqual(system.guidance_period, 0.05)

    def test_default_guidance_is_not_shared_between_systems(self):
        first = HomingSystem(**self.make_kwargs())
        second = HomingSystem(**self.make_kwargs())

        self.assertIsNot(first.guidance, second.guidance)

    def test_accepts_any_guidance_law(self):
        law = ConstantTurnRate(rate=0.5)

        system = HomingSystem(**self.make_kwargs(guidance=law))

        self.assertIs(system.guidance, law)

    def test_rejects_a_guidance_that_is_not_a_law(self):
        with self.assertRaises(pydantic.ValidationError):
            HomingSystem(**self.make_kwargs(guidance=4.0))

    def test_non_positive_guidance_period_is_rejected(self):
        for guidance_period in (0.0, -0.05):
            with self.subTest(guidance_period=guidance_period):
                with self.assertRaises(pydantic.ValidationError):
                    HomingSystem(**self.make_kwargs(guidance_period=guidance_period))

    def test_not_a_number_guidance_period_is_rejected(self):
        # NaN > 0 is false, so the bound check rejects it.
        with self.assertRaises(pydantic.ValidationError):
            HomingSystem(**self.make_kwargs(guidance_period=float("nan")))

    def test_infinite_guidance_period_means_one_sub_step_per_step(self):
        # "Maximum sub-step" has no upper bound: a period longer than the
        # step gives one sub-step (see test_guided_flight), so inf is valid.
        system = HomingSystem(**self.make_kwargs(guidance_period=float("inf")))

        self.assertEqual(system.guidance_period, float("inf"))


if __name__ == "__main__":
    unittest.main()
