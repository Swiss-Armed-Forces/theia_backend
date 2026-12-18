Changelog
=========

Notable changes per release. The format follows `Keep a Changelog
<https://keepachangelog.com>`_, versions are git tags (see "Publishing a new
release" in the README). Theia is in an experimental phase: interfaces and
scenario files can change between releases, and such changes are listed under
**Changed**. Only releases from 0.6.0 on are documented.

Unreleased
----------

Nothing yet.

0.6.0 (2026-12-18)
------------------

Added
~~~~~

- **Proportional navigation for homing projectiles.** ``HomingSystem`` steers
  with pure proportional navigation instead of the former lead solver, with a
  terminal snap and a swept closest-approach check so that fast interceptors do
  not step over their target. See ``doc/source/concepts/homing_system.rst``.
- **Pluggable guidance laws.** Guidance is separated from the flight of the
  projectile (``theia.guidance_law``, ``theia.guided_flight``). The law of an
  indirect-fire effector is set with the optional ``projectile_guidance`` field
  of the scenario, selected by a ``type`` tag. Default: proportional navigation
  with gain 4, so scenarios without the field stay valid.
- Player actions: the ``Action`` interface, ``ActionController`` and the events
  ``ActionExecutedEvent`` and ``ActionRejectedEvent``; API endpoints that
  expose the actions and report on the action space.
- Camp sites and transport times between them in the scenario file.
- Intelligence: ``IntelSensor`` and ``IntelController`` integrate knowledge
  from sources that are not radars or EO sensors; known static targets can be
  given in the scenario.
- ``ShooterRevealController`` and ``TargetInfo.is_airborne``.
- ``SwitchableMonostaticRadarController``; a termination criterion in the
  scenario file; stopping the simulation via an endpoint or Ctrl+C; a damage
  model for killing targets.
- API: an endpoint for querying the radar state; GeoJSON range annotations for
  direct- and indirect-fire GBADs and monostatic radars.
- The scenario start time can be set programmatically.
- A function that converts a geodetic rate into an ECEF velocity; the WGS84
  coordinate transformations are in a separate module.
- This changelog

Changed
~~~~~~~

- **Homing projectiles fly different paths.** Because of proportional
  navigation, their trajectories differ from earlier versions. Their
  ``velocity`` is now the instantaneous velocity, of constant magnitude
  (formerly the displacement of the last step divided by its duration).
- GBADs engage only airborne tracks.
- ``PlayerController`` was renamed ``ActionController``; root controllers of a
  simulation must be ``ControllerGroup``\ s.
- ``TrackInitEvent`` no longer carries a ``target_id``, so as not to leak
  information; event messages belong to a party.
- The GeoJSON handling of the API server was reworked.
- Indirect-fire GBADs report their range as circles.
- ``Trajectory`` computes its derivatives instead of storing them.

Fixed
~~~~~

- ``HomingSystem`` reported a wrong velocity.
- The Doppler gate of monostatic radars is applied.
- Shots report the ammunition left after the shot.
- ``BallisticMissileFactory`` ignored ``t_start``.
- Names of radars and GBADs in the scenario file reach their controllers.
- ``ShooterRevealController`` no longer reveals self-destructing shots.
- ``ConstantSphereTerrainModel``, ``ControllerGroup`` constructors with
  subclass parameters, and several tracking bugs.

Performance
~~~~~~~~~~~

- Faster track construction and querying, and further lazy loading in
  ``LogLoader``.
- Scripts for benchmarking the game demo.
