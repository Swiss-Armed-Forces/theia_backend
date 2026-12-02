from __future__ import annotations

import abc
import cProfile
import datetime
import itertools
import time
from copy import deepcopy

import numpy as np

from theia.config import UNKNOWN_ID, UNKNOWN_TIME
from theia.detection.active import calculate_monostatic_detection
from theia.detection.pcl import PclDetector
from theia.detection.pet import PetDetector
from theia.detection.visual import VisualDetector
from theia.distance import line_of_sight_distance
from theia.effectors import (
    DirectFireEffector,
    IndirectFireEffector,
    NoLosException,
    OnCooldownException,
    OutOfAttacksException,
    OutOfRangeException,
    TooManyInFlightException,
)
from theia.radar_equation import calculate_maximum_monostatic_range
from theia.simulation.actions import Action
from theia.simulation.controllers.action_controller import ActionController
from theia.simulation.controllers.controller_group import ControllerGroup
from theia.simulation.controllers.homing_effector import HomingSystem
from theia.simulation.controllers.living_controller import LivingController
from theia.simulation.damage_model import AbstractDamageModel
from theia.terrain import AbstractTerrainModel
from theia.types import (
    AbstractEffector,
    AbstractEventListener,
    AbstractTracker,
    Entity,
    Event,
    IdProvider,
    IntelDetection,
    IntelSensor,
    KillEvent,
    MonostaticRadarDetection,
    MonostaticSensor,
    PclDetection,
    PclSensor,
    PetDetection,
    PetMeasurementModel,
    PetSensor,
    Receiver,
    SimulationContext,
    SituationalPicture,
    Snapshot,
    Target,
    TextEvent,
    Trigger,
    VisualDetection,
    VisualSensor,
    name_and_id,
)


class TerminationCriterion(abc.ABC):
    @abc.abstractmethod
    def is_terminated(self, snapshot: Snapshot) -> bool:
        raise FileNotFoundError()


class TimeCriterion(TerminationCriterion):
    def __init__(self, end_time: datetime.datetime):
        self._end_time = end_time

    def is_terminated(self, snapshot: Snapshot) -> bool:
        return snapshot.time > self._end_time


class NeverCriterion(TerminationCriterion):
    def is_terminated(self, snapshot: Snapshot):
        return False


class Simulator(Trigger, AbstractEventListener):
    def __init__(
        self,
        pcl_detector: PclDetector,
        pet_detector: PetDetector,
        blue_controller: ControllerGroup,
        red_controller: ControllerGroup,
        blue_tracker: AbstractTracker,
        red_tracker: AbstractTracker,
        start_time: datetime.datetime,
        time_step: datetime.timedelta,
        min_time_per_step: datetime.timedelta,
        termination_criterion: TerminationCriterion,
        rng: np.random.Generator,
        listener: AbstractSimulationListener,
        terrain_model: AbstractTerrainModel,
        damage_model: AbstractDamageModel,
        visual_detector: VisualDetector | None = None,
        simulate_clutter: bool = True,
        id_provider: IdProvider | None = None,
        shot_association_tolerance: float = 250.0,
    ):
        """
        Parameters
        ----------
        pcl_detector: PclDetector
            PCL Detector
        pet_detector: PetDetector
            PET detector
        blue_controller: ControllerGroup
            Handles all blue behaviour. A group, so that projectiles fired by
            blue can be added to it.
        red_controller: ControllerGroup
            Handles all red behaviour. A group, so that projectiles fired by
            red can be added to it.
        blue_tracker: AbstractTracker
            Tracker that generates the blue situational pictures
            (it detects red targets)
        red_tracker: AbstractTracker
            Tracker that generates the red situational pictures
            (it detects blue targets)
        start_time: datetime.datetime
            Initial time at the start of the simulation
        time_step: datetime.timedelta
            Duration of a single iteration [s]
        min_time_per_step: datetime.timedelta
            Minimum time to be spent for an iteration [s]
            Needed because we need to control the update rate for
            human interactivity.
        termination_criterion: TerminationCriterion
            Determines when the simulation stops.
        rng: np.random.Generator
            Pseudo-random number generator (RNG)
        listener: AbstractSimulationListener
            Called when intermediate results are available
        visual_detector: Optional[VisualDetector], default None
            Visual line-of-sight detector
        simulate_clutter: bool, default True
            Whether to simulate clutter detections
        shot_association_tolerance: float, default 250.0
            Tolerance [m] for matching track positions to actual targets for direct shots
        """
        super().__init__()
        self._pcl_detector = pcl_detector
        self._pet_detector = pet_detector
        self._visual_detector = (
            VisualDetector(terrain=terrain_model)
            if visual_detector is None
            else visual_detector
        )
        for name, controller in (
            ("blue_controller", blue_controller),
            ("red_controller", red_controller),
        ):
            if not isinstance(controller, ControllerGroup):
                raise TypeError(
                    f"{name} must be a ControllerGroup, not {type(controller).__name__}"
                )
        self._blue_controller = blue_controller
        self._red_controller = red_controller
        self._blue_tracker = blue_tracker
        self._red_tracker = red_tracker
        self._t = start_time
        """Current time of the simulation"""
        self._dt = time_step
        self._minimum_seconds_per_step: float = float(min_time_per_step.seconds)
        """Minimum amount of time to spend on an iteration."""
        self._termination_criterion = termination_criterion
        self._rng = rng
        self._listener = listener
        self._simulate_clutter = simulate_clutter
        self._terrain_model = terrain_model
        self._damage_model = damage_model

        self._events: list[Event] = []
        self._blue_monostatic_radars: list[MonostaticSensor] = []
        self._blue_pcl_sensors: list[PclSensor] = []
        self._blue_visual_sensors: list[VisualSensor] = []
        self._blue_intel_sensors: list[IntelSensor] = []
        self._blue_targets: list[Target] = []
        self._blue_effectors: list[AbstractEffector] = []
        self._red_monostatic_radars: list[MonostaticSensor] = []
        self._red_pcl_sensors: list[PclSensor] = []
        self._red_visual_sensors: list[VisualSensor] = []
        self._red_intel_sensors: list[IntelSensor] = []
        self._red_targets: list[Target] = []
        self._red_effectors: list[AbstractEffector] = []
        self._blue_pet_receivers: list[Receiver] = []
        self._red_pet_receivers: list[Receiver] = []
        self._detection_id = 0
        self._time_of_last_detection: dict[int, datetime.datetime] = {}
        """Time of latest detection for each sensor ID."""
        self._pet_sensor_ids: dict[tuple[int, int], int] = {}
        """IDs of PET sensors. Keys are (rx ID, tx ID) tuples."""
        self._id_provider = id_provider if id_provider is not None else IdProvider()
        self._shot_association_tolerance = shot_association_tolerance
        self._is_stop_requested = False
        """Whether the simulation is to end at the next iteration."""
        self._has_ended = False

        # Allow external reaction to simulation events.
        # Useful e. g. to expose simulation state to an API.
        self.set_listener(listener)

        # Give the controllers access to this simulation's context.
        context = SimulationContext(
            id_provider=self._id_provider, start_time=start_time
        )
        self._blue_controller.bind(context)
        self._red_controller.bind(context)

        # Broadcast events to controllers.
        self.register_event_listener(self._blue_controller)
        self.register_event_listener(self._red_controller)

        # Listen to events triggered by the controllers.
        self._blue_controller.register_event_listener(self)
        self._red_controller.register_event_listener(self)
        # Listen to events triggered by the trackers.
        self._blue_tracker.register_event_listener(self)
        self._red_tracker.register_event_listener(self)

    def _next_free_sensor_id(self) -> int:
        return (
            max(
                [r.id for r in self._blue_monostatic_radars]
                + [r.id for r in self._red_monostatic_radars]
                + [s.id for s in self._blue_pcl_sensors]
                + [s.id for s in self._red_pcl_sensors]
            )
            + 1
        )

    def set_listener(self, listener: AbstractSimulationListener):
        self._listener = listener
        self._listener.register_simulator(self)

    def get_situational_picture_blue(self) -> SituationalPicture:
        # for target in self._red_targets
        return SituationalPicture(
            time=self._t,
            friendly_pet_receivers=self._blue_pet_receivers,
            friendly_radars=self._blue_monostatic_radars + self._blue_pcl_sensors,
            friendly_targets=self._blue_targets,
            enemy_targets=self._blue_tracker.get_tracks(),
        )

    def get_situational_picture_red(self) -> SituationalPicture:
        return SituationalPicture(
            time=self._t,
            friendly_pet_receivers=self._red_pet_receivers,
            friendly_radars=self._red_monostatic_radars + self._red_pcl_sensors,
            friendly_targets=self._red_targets,
            enemy_targets=self._red_tracker.get_tracks(),
        )

    def _root_controller(self, is_blue: bool) -> ControllerGroup:
        return self._blue_controller if is_blue else self._red_controller

    def assign_action(self, is_blue: bool, action: Action) -> bool:
        """
        Give an order to a side.

        Returns
        -------
        bool
            Whether the side accepts actions, i. e. whether it is
            user-controlled. Whether the action is possible is only decided
            when it is executed; a rejection is reported as an event.
        """
        return self._root_controller(is_blue).assign_action(action)

    def is_user_controlled(self, is_blue: bool) -> bool:
        return isinstance(self._root_controller(is_blue), ActionController)

    def take_snapshot(self) -> Snapshot:
        return Snapshot(
            time=self._t,
            blue_monostatic_radars=self._blue_monostatic_radars,
            blue_pcl_sensors=self._blue_pcl_sensors,
            blue_targets=self._blue_targets,
            red_monostatic_radars=self._red_monostatic_radars,
            red_pcl_sensors=self._red_pcl_sensors,
            red_targets=self._red_targets,
        )

    def _calculate_monostatic_detections(
        self,
        is_scanner_blue: bool,
    ) -> list[MonostaticRadarDetection]:
        """
        Calculate active radar detections at the current time step.
        Includes clutter.

        Parameters
        ----------
        is_scanner_blue: bool
            Whether the scanning part ("hunter") is blue; otherwise it is red

        Notes
        -----
        The active detections are assumed to take place at a fixed period
        (the receiver's rotation time) all at once.
        No angular update is implemented.
        """
        detections: list[MonostaticRadarDetection] = []
        sensors = (
            self._blue_monostatic_radars
            if is_scanner_blue
            else self._red_monostatic_radars
        )
        targets = self._red_targets if is_scanner_blue else self._blue_targets
        for radar in sensors:
            time_of_last_detection = self._time_of_last_detection.get(
                radar.id,
                datetime.datetime(
                    year=1900,
                    month=1,
                    day=1,
                    tzinfo=self._t.tzinfo,
                ),
            )
            if (
                self._t - time_of_last_detection
            ).total_seconds() < radar.receiver.rotation_time:
                # No new detections.
                continue
            for target in targets:
                det = calculate_monostatic_detection(
                    self._terrain_model,
                    radar,
                    target,
                    rng=self._rng,
                    error_model=radar.error_model,
                )
                if det is not None:
                    det.time = self._t
                    det.detection_id = self._detection_id
                    self._detection_id += 1
                    detections.append(det)
            self._time_of_last_detection[radar.id] = self._t
            # Simulate clutter.
            if self._simulate_clutter:
                max_range = calculate_maximum_monostatic_range(radar)
                clutter_detections = radar.error_model.sample_clutter(
                    radar,
                    self._rng,
                    max_range,
                )
                for d in clutter_detections:
                    d.detection_id = self._detection_id
                    self._detection_id += 1
                    d.time = self._t
                    detections.append(d)
        return detections

    def _calculate_pcl_detections(self, is_scanner_blue: bool) -> list[PclDetection]:
        """
        Calculate PCL detections at the current time step.
        Does not include clutter.

        Parameters
        ----------
        is_scanner_blue: bool
            Whether the scanning part ("hunter") is blue; otherwise it is red

        Notes
        -----
        The detections are assumed to take place at a fixed period
        (the receiver's rotation time) all at once.
        No angular update is implemented.
        """
        detections: list[PclDetection] = []
        sensors = self._blue_pcl_sensors if is_scanner_blue else self._red_pcl_sensors
        targets = self._red_targets if is_scanner_blue else self._blue_targets
        for sensor in sensors:
            time_of_last_detection = self._time_of_last_detection.get(
                sensor.id,
                datetime.datetime(
                    year=1900,
                    month=1,
                    day=1,
                    tzinfo=self._t.tzinfo,
                ),
            )
            if (
                self._t - time_of_last_detection
            ).total_seconds() < sensor.receiver.rotation_time:
                # No new detections.
                continue
            for target in targets:
                det = self._pcl_detector.calculate_pcl_detection(
                    self._rng,
                    sensor,
                    target,
                )
                if det is not None:
                    det.time = self._t
                    det.detection_id = self._detection_id
                    self._detection_id += 1
                    detections.append(det)
            self._time_of_last_detection[sensor.id] = self._t
            # Simulate clutter.
            if self._simulate_clutter:
                # TODO: Implement PCL clutter sampling.
                pass
        return detections

    def _calculate_pet_detections(self, is_scanner_blue: bool) -> list[PetDetection]:
        """
        Calculate PET detections at the current time step.
        Does not include clutter.

        Parameters
        ----------
        is_scanner_blue: bool
            Whether the scanning part ("hunter") is blue; otherwise it is red

        Notes
        -----
        The detections are assumed to take place at a fixed period
        (the receiver's rotation time) all at once.
        No angular update is implemented.
        """
        detections: list[PetDetection] = []

        sensors = self._blue_pet_sensors if is_scanner_blue else self._red_pet_sensors

        for sensor in sensors:
            time_of_last_detection = self._time_of_last_detection.get(
                sensor.id,
                datetime.datetime(
                    year=1900,
                    month=1,
                    day=1,
                    tzinfo=self._t.tzinfo,
                ),
            )
            if (
                self._t - time_of_last_detection
            ).seconds < sensor.receiver.rotation_time:
                # No new detections.
                continue

            det = self._pet_detector.calculate_pet_detection(
                sensor,
                sensor.target,
                self._rng,
            )
            if det is not None:
                det.time = self._t
                det.detection_id = self._detection_id
                self._detection_id += 1
                detections.append(det)
            self._time_of_last_detection[sensor.receiver.id] = self._t
            # Simulate clutter.
            if self._simulate_clutter:
                # TODO: Implement PET clutter sampling.
                pass

        return detections

    def _calculate_intel_detections(
        self, is_scanner_blue: bool
    ) -> list[IntelDetection]:
        """
        Calculate intel detections at the current time step.
        Each intel sensor reports the ground truth of its trajectory's target.

        Parameters
        ----------
        is_scanner_blue: bool
            Whether the scanning part ("hunter") is blue; otherwise it is red
        """
        detections: list[IntelDetection] = []
        sensors = (
            self._blue_intel_sensors if is_scanner_blue else self._red_intel_sensors
        )
        for sensor in sensors:
            target = sensor.detect(self._t)
            if target is not None:
                detections.append(
                    IntelDetection(
                        detection_id=self._detection_id,
                        time=self._t,
                        target=target,
                        sigma=sensor.sigma,
                    )
                )
                self._detection_id += 1
        return detections

    def _calculate_visual_detections(self, is_scanner_blue: bool) -> list[PetDetection]:
        """
        Calculate visual detections at the current time step.
        Does not include clutter.

        Parameters
        ----------
        is_scanner_blue: bool
            Whether the scanning part ("hunter") is blue; otherwise it is red

        Notes
        -----
        The detections are assumed to take place at a fixed period
        (the receiver's rotation time) all at once.
        No angular update is implemented.
        """
        detections: list[VisualDetection] = []

        sensors = (
            self._blue_visual_sensors if is_scanner_blue else self._red_visual_sensors
        )
        targets = self._red_targets if is_scanner_blue else self._blue_targets
        for sensor, target in itertools.product(sensors, targets):
            detection = self._visual_detector.calculate_visual_detection(
                self._rng,
                sensor,
                target,
            )
            if detection is not None:
                detection.time = self._t
                detection.detection_id = self._detection_id
                self._detection_id += 1
                detections.append(detection)

        # Simulate clutter.
        if self._simulate_clutter:
            # TODO: Implement visual clutter sampling? (deception)
            pass

        return detections

    def _execute_attacks(self, is_blue: bool):
        """
        Execute direct and indirect shots.
        """
        # TODO: The TextEvents below are created with id=-1 and broadcast via
        # _broadcast_event, which bypasses on_event. They therefore never get an
        # ID from the IdProvider (Entity.EVENT) and are not logged. Decide
        # whether they should go through on_event like all other events.
        firing_effectors = (
            self._blue_firing_effectors if is_blue else self._red_firing_effectors
        )
        targets = self._red_targets if is_blue else self._blue_targets

        if len(targets) == 0:
            return

        for effector, point in firing_effectors:
            # Identify the target closest to the shot.
            distances = [
                line_of_sight_distance(
                    point.lat,
                    point.lon,
                    point.alt,
                    t.lat,
                    t.lon,
                    t.alt,
                )
                for t in targets
            ]
            min_index, min_dist = min(
                enumerate(distances),
                key=lambda pair: pair[1],
            )
            target = targets[min_index]
            # The difference between the track and the ground truth may be too
            # large for the shot to actually be aimed at (and therefore able
            # to hit) this target. The effector still fires and consumes
            # ammo/cadence using the closest target purely to evaluate
            # range/LOS.
            # Reason: Theia should be able to represent ammunition wasted
            # due to tracking errors, rather than silently withholding the
            # shot whenever the track doesn't line up with the ground truth.
            associated = min_dist <= self._shot_association_tolerance

            # Process the shot.
            if isinstance(effector, DirectFireEffector):
                try:
                    # The effector's behaviour is correct when exceptions are raised.
                    # No need to react here.
                    shot = effector.fire(target, self._t)
                    self.on_event(shot)
                except NoLosException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"No LOS between effector {name_and_id(effector.name, effector.id)} and target {name_and_id(target.name, target.id)}",
                        )
                    )
                    continue
                except OutOfRangeException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Out of range between effector {name_and_id(effector.name, effector.id)} and target {name_and_id(target.name, target.id)}",
                        )
                    )
                    continue
                except OutOfAttacksException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Out of ammo: effector {name_and_id(effector.name, effector.id)}, target {name_and_id(target.name, target.id)}",
                        )
                    )
                    continue
                except OnCooldownException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Effector {name_and_id(effector.name, effector.id)} on cooldown",
                        )
                    )
                    continue

                if not associated:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Effector {name_and_id(effector.name, effector.id)} fired on a tracking "
                            "error - no real target close enough to hit",
                        )
                    )
                elif self._damage_model.is_lethal(shot):
                    event = KillEvent(
                        id=self._id_provider.increment(Entity.EVENT),
                        time=self._t,
                        target_id=target.id,
                        party=target.info.party,
                        target_name=target.name,
                    )
                    self._events.append(event)
                    self._broadcast_event(event)
            elif isinstance(effector, IndirectFireEffector):
                try:
                    # The effector's behaviour is correct when exceptions are raised.
                    # No need to react here.
                    shot = effector.fire(target, self._t)
                    self.on_event(shot)
                except OutOfRangeException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Out of range between effector {name_and_id(effector.name, effector.id)} and target {name_and_id(target.name, target.id)}",
                        )
                    )
                    continue
                except OutOfAttacksException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Out of ammo: effector {name_and_id(effector.name, effector.id)}, target {name_and_id(target.name, target.id)}",
                        )
                    )
                    continue
                except OnCooldownException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Effector {name_and_id(effector.name, effector.id)} on cooldown",
                        )
                    )
                    continue
                except TooManyInFlightException:
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Effector {name_and_id(effector.name, effector.id)} already has "
                            f"{effector.n_in_flight} projectile(s) in flight",
                        )
                    )
                    continue

                if not associated:
                    # The launch still happens and consumes ammo/cadence.
                    # It is aimed at the assigned track regardless of whether
                    # that track actually corresponds to a real, nearby
                    # target. If it doesn't, the projectile will simply fail
                    # to find anything once it gets there.
                    self._broadcast_event(
                        TextEvent(
                            id=-1,
                            time=self._t,
                            text=f"Effector {name_and_id(effector.name, effector.id)} launched on a "
                            "tracking error - no real target close enough "
                            "to associate the track with",
                        )
                    )

                projectile = deepcopy(shot.projectile)
                projectile.id = self._id_provider.increment(Entity.DIRECT_FIRE_EFFECTOR)
                projectile_id = self._id_provider.increment(Entity.TARGET)
                projectile_controller = HomingSystem(
                    target_id=projectile_id,
                    info=effector.projectile_info,
                    speed=effector.projectile_speed,
                    max_dist=effector.projectile_max_dist,
                    navigation_gain=effector.projectile_navigation_gain,
                    point=effector.point,
                    rcs=effector.projectile_rcs,
                    effector=projectile,
                    assigned_track_id=shot.track_id,
                    terrain=self._terrain_model,
                    name=effector.projectile_name,
                    source_effector=effector,
                )
                living = LivingController(
                    child=projectile_controller, target_id=projectile_id
                )
                controller_group = (
                    self._blue_controller if is_blue else self._red_controller
                )
                controller_group.add_controller(living)

                self._broadcast_event(
                    TextEvent(
                        id=-1,
                        time=self._t,
                        text=f"Effector {name_and_id(effector.name, effector.id)} ⤼ track #{shot.track_id} (projectile {name_and_id(effector.projectile_name, projectile_id)})",
                    )
                )
            else:
                raise RuntimeError("This part should never be reached!")

    def advance(self) -> bool:
        """
        Advance the simulation by a single iteration.

        Returns
        -------
        bool
            Whether the iteration has run sucessfully
        """
        start_time = time.time()

        if self._has_ended:
            return False

        if self._is_stop_requested or self._termination_criterion.is_terminated(
            self.take_snapshot()
        ):
            self._listener.on_end()
            self._has_ended = True
            return False

        # Reset events.
        self._events = []

        # Build situational picture.
        blue_situational_picture = self.get_situational_picture_blue()
        red_situational_picture = self.get_situational_picture_red()

        self._listener.on_situational_picture(blue_situational_picture, True)
        self._listener.on_situational_picture(red_situational_picture, False)

        self._blue_controller.update(blue_situational_picture, self._dt)
        self._red_controller.update(red_situational_picture, self._dt)

        # Fight before updating the world.
        # Otherwise, the shots always miss because the situational picture refers
        # to the time step before the update.
        self._blue_firing_effectors = self._blue_controller.firing_effectors
        self._red_firing_effectors = self._red_controller.firing_effectors

        self._execute_attacks(is_blue=True)
        self._execute_attacks(is_blue=False)

        # Update world according to behaviour informed by situational picture.
        self._blue_monostatic_radars = self._blue_controller.monostatic_sensors
        self._blue_pcl_sensors = self._blue_controller.pcl_sensors
        self._blue_visual_sensors = self._blue_controller.visual_sensors
        self._blue_intel_sensors = self._blue_controller.intel_sensors
        self._blue_targets = self._blue_controller.targets
        self._red_monostatic_radars = self._red_controller.monostatic_sensors
        self._red_pcl_sensors = self._red_controller.pcl_sensors
        self._red_visual_sensors = self._red_controller.visual_sensors
        self._red_intel_sensors = self._red_controller.intel_sensors
        self._red_targets = self._red_controller.targets

        self._blue_pet_receivers = self._blue_controller.pet_receivers
        self._blue_pet_sensors: list[PetSensor] = []
        for rx, target in itertools.product(
            self._blue_pet_receivers, self._red_targets
        ):
            if target.transmitter is not None:
                sensor = PetSensor(
                    id=self._pet_sensor_ids.get(
                        (rx.id, target.id),
                        self._next_free_sensor_id(),
                    ),
                    transmitter=target.transmitter,
                    receiver=rx,
                    target=target,
                    error_model=PetMeasurementModel(),
                )
                self._blue_pet_sensors.append(sensor)
                self._pet_sensor_ids[(rx.id, target.id)] = sensor.id

        self._red_pet_receivers = self._red_controller.pet_receivers
        self._red_pet_sensors: list[PetSensor] = []
        for rx, target in itertools.product(
            self._red_pet_receivers, self._blue_targets
        ):
            if target.transmitter is not None:
                sensor = PetSensor(
                    id=self._pet_sensor_ids.get(
                        (rx.id, target.id),
                        self._next_free_sensor_id(),
                    ),
                    transmitter=target.transmitter,
                    receiver=rx,
                    target=target,
                    error_model=PetMeasurementModel(),
                )
                self._red_pet_sensors.append(sensor)
                self._pet_sensor_ids[(rx.id, target.id)] = sensor.id

        # Update the time stamp.
        self._t += self._dt

        # Detect RED targets.
        blue_active_radar_detections = self._calculate_monostatic_detections(
            is_scanner_blue=True
        )
        red_active_radar_detections = self._calculate_monostatic_detections(
            is_scanner_blue=False
        )
        blue_pcl_detections = self._calculate_pcl_detections(is_scanner_blue=True)
        red_pcl_detections = self._calculate_pcl_detections(is_scanner_blue=False)
        blue_pet_detections = self._calculate_pet_detections(is_scanner_blue=True)
        red_pet_detections = self._calculate_pet_detections(is_scanner_blue=False)
        blue_visual_detections = self._calculate_visual_detections(is_scanner_blue=True)
        red_visual_detections = self._calculate_visual_detections(is_scanner_blue=False)
        blue_intel_detections = self._calculate_intel_detections(is_scanner_blue=True)
        red_intel_detections = self._calculate_intel_detections(is_scanner_blue=False)

        # Track.
        self._blue_tracker.add_detections(
            blue_active_radar_detections,
            blue_pcl_detections,
            blue_pet_detections,
            blue_visual_detections,
            blue_intel_detections,
            self._id_provider,
        )
        self._red_tracker.add_detections(
            red_active_radar_detections,
            red_pcl_detections,
            red_pet_detections,
            red_visual_detections,
            red_intel_detections,
            self._id_provider,
        )

        # Log.
        self._listener.on_snapshot(self.take_snapshot())
        self._listener.on_detections(
            blue_active_radar_detections,
            blue_pcl_detections,
            blue_pet_detections,
            is_blue=True,
        )
        self._listener.on_detections(
            red_active_radar_detections,
            red_pcl_detections,
            red_pet_detections,
            is_blue=False,
        )
        self._listener.on_events(self._events)

        stop_time = time.time()

        # Sleep the remaining time for an update.
        time_step_on_update = stop_time - start_time
        sleep_time = self._minimum_seconds_per_step - time_step_on_update
        if sleep_time > 0:
            time.sleep(sleep_time)

        return True

    def request_stop(self):
        """
        End the simulation at the next iteration, regardless of the
        termination criterion.

        Thread-safe. The listener's ``on_end`` is called by the next
        :meth:`advance`.
        """
        self._is_stop_requested = True

    def has_ended(self) -> bool:
        """
        Whether the simulation is over, i. e. the listener's ``on_end`` has been
        called (for a ``FileLogger``: the log file has been written).
        """
        return self._has_ended

    def set_speedup(self, speedup_factor: float):
        self._minimum_seconds_per_step = self._dt.seconds / speedup_factor

    def get_speedup(self) -> float:
        return self._dt.seconds / max(1e-6, self._minimum_seconds_per_step)

    def on_event(self, event: Event):
        # Fill in missing information.
        if event.id == UNKNOWN_ID:
            event.id = self._id_provider.increment(Entity.EVENT)
        if event.time == UNKNOWN_TIME:
            event.time = deepcopy(self._t)

        # Broadcast.
        self._broadcast_event(event)

        # Log.
        self._events.append(event)


def run_simulation_until_completion(simulator: Simulator):
    is_running = True
    while is_running:
        is_running = simulator.advance()
    print("============================")
    print("DONE!")
    print("============================")


def run_with_profile(fn, profile_path: str):
    def wrapper(*args, **kwargs):
        cProfile.runctx(
            "fn(*args, **kwargs)",
            globals={"fn": fn},
            locals={"args": args, "kwargs": kwargs},
            filename=profile_path,
        )

    return wrapper


class AbstractSimulationListener(abc.ABC):
    @abc.abstractmethod
    def register_simulator(self, simulator: Simulator):
        raise NotImplementedError()

    @abc.abstractmethod
    def on_snapshot(self, snapshot: Snapshot):
        raise NotImplementedError()

    @abc.abstractmethod
    def on_situational_picture(
        self,
        situational_picture: SituationalPicture,
        is_blue: bool,
    ):
        raise NotImplementedError()

    @abc.abstractmethod
    def on_detections(
        self,
        active_radar_detections: list[MonostaticRadarDetection],
        pcl_detections: list[PclDetection],
        pet_detections: list[PetDetection],
        is_blue: bool,
    ):
        raise NotImplementedError()

    @abc.abstractmethod
    def on_end(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def on_events(self, events: list[Event]):
        raise NotImplementedError()


def profile_simulation_until_completion(
    simulator: Simulator,
    profile_path: str = "sim_thread.prof",
):
    f = run_with_profile(run_simulation_until_completion, profile_path=profile_path)
    f(simulator)
