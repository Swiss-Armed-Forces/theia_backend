.. _homing_system:

Homing system (proportional navigation)
=======================================

.. note::

   Design document, status: **draft for review** (2026-11-30). Once the
   implementation is done, the "Design decisions" and "Out of scope" sections
   are kept as rationale; the rest is the user documentation.

A homing system (``HomingSystem``, ``theia.simulation.controllers.homing_effector``)
is a projectile launched by an ``IndirectFireEffector`` at an assigned track,
for example a PAC-2/3 interceptor or an interceptor drone. It flies at constant
speed and steers with *pure proportional navigation* (PN): it turns
proportionally to how fast the line of sight to the target rotates. If the line
of sight does not rotate, the missile is on a collision course and flies
straight.

Guidance law
------------

All vectors are ECEF (WGS84) Cartesian vectors in metres and metres per second.
:math:`R_T, V_T` are the target's position and velocity as extrapolated from the
assigned track, :math:`R_M, V_M` those of the missile. Following
:cite:`Siouris2004`, the relative position and velocity are

.. math::

    R_r = R_T - R_M, \qquad V_r = V_T - V_M .

The line-of-sight (LOS) angular rate vector is

.. math::

    \omega = \frac{R_r \times V_r}{R_r \cdot R_r} \quad [\mathrm{rad/s}],

the unit lift vector is

.. math::

    \mathbf{1}_L = \frac{\omega \times V_M}{\lVert \omega \times V_M \rVert},

and the commanded lateral acceleration has magnitude

.. math::

    a_{L} = G_1 \, \lVert \omega \times V_M \rVert \quad [\mathrm{m/s^2}],

where :math:`G_1` is the dimensionless navigation gain
(``navigation_gain``). The commanded acceleration vector is
:math:`a = a_L \mathbf{1}_L = G_1 \, (\omega \times V_M)`.

Properties used throughout the implementation and the tests:

- :math:`a \perp V_M`. The command only turns the missile; it never speeds it
  up or slows it down. This is why "pure" PN fits the constant-speed
  assumption exactly.
- :math:`\omega = 0` if and only if :math:`R_r \parallel V_r`, i. e. the target
  keeps a constant bearing (collision course) or the missile flies straight
  at/away from it. Then :math:`a = 0`.
- :math:`a` is linear in :math:`G_1`. :math:`G_1 = 0` means a straight flight.
- Typical gains are 3 to 5. Below about 2 the missile does not converge on a
  moving target.

Degenerate cases (no division by zero, no NaN):

- :math:`R_r = 0` (missile on the target): :math:`\omega := 0`.
- :math:`\omega \times V_M = 0` (no LOS rotation, or rotation axis parallel to
  the flight direction): :math:`a := 0`, the missile keeps its heading.

Motion model
------------

The missile is a point mass with constant speed :math:`V = \lVert V_M \rVert`
(``speed``). There is no gravity, drag, thrust profile, autopilot lag, or
acceleration limit (see `Out of scope`_).

Within a guidance sub-step of length :math:`h`, the commanded acceleration is
held constant in the missile's body frame, so the missile flies an exact
circular arc. With :math:`e_1 = V_M / V`, :math:`e_2 = \mathbf{1}_L` and the
turn rate :math:`\Omega = a_L / V`:

.. math::

    V_M(h) &= V \left( \cos(\Omega h)\, e_1 + \sin(\Omega h)\, e_2 \right), \\
    R_M(h) &= R_M + \frac{V}{\Omega}
        \left( \sin(\Omega h)\, e_1 + (1 - \cos(\Omega h))\, e_2 \right).

For :math:`\Omega h \to 0` this becomes the straight line
:math:`R_M + V h\, e_1`. The arc conserves the speed exactly, unlike an Euler
step followed by renormalisation.

Simulation step
---------------

One ``update(situational_picture, dt)`` at time :math:`t` does:

1. **Out of fuel.** If the remaining distance ``max_dist - travelled_dist`` is
   less than :math:`V \cdot dt`, the missile commits suicide.
2. **Track lookup.** If the assigned track is no longer in
   ``situational_picture.enemy_targets``, the missile commits suicide.
   Otherwise the track is evaluated once at :math:`t`, giving
   :math:`R_T, V_T`. Within the step the target is extrapolated linearly,
   :math:`R_T(\tau) = R_T + V_T \tau`.
3. **Launch heading.** On the first update the missile has no velocity yet
   (PN needs one: with :math:`V_M = 0` it commands nothing). The missile is
   launched at speed :math:`V` towards the *predicted intercept point*
   :math:`R_T + V_T t_I`, where :math:`t_I` is the earliest
   :math:`t \ge 0` with

   .. math::

       \lVert R_r + V_T t \rVert = V t
       \iff (V_T \cdot V_T - V^2)\, t^2 + 2 (R_r \cdot V_T)\, t
           + R_r \cdot R_r = 0 ,

   i. e. the point where a missile flying straight meets a target that keeps
   its velocity (collision course). If no such :math:`t` exists (a target
   faster than the missile, receding or passing too far away), the missile
   is launched along the line of sight :math:`R_r` instead.
4. **Terminal snap.** If the target's predicted position :math:`R_T(dt)` lies
   within reach, :math:`\lVert R_T(dt) - R_M \rVert \le V \cdot dt`, the
   missile flies straight onto :math:`R_T(dt)` and the step ends there. Its
   velocity then points along that last leg, with magnitude :math:`V`. The
   check is done once, at the start of the step: by the triangle inequality,
   a point not within reach at the start cannot come within the remaining
   reach after any sub-step.
5. **Guidance sub-steps.** Otherwise, the step is divided into
   :math:`n = \lceil dt / h_{\max} \rceil` sub-steps of length :math:`h = dt / n`
   (``guidance_period`` :math:`= h_{\max}`). Each sub-step evaluates the
   guidance law and flies the arc above.
6. **Swept closest-approach check.** In each sub-step the missile's offset
   from the (linearly extrapolated) target, :math:`d(s) = R_M(s) - R_T(s)`,
   is treated as linear in :math:`s \in [0, h]`, with the missile moving along
   the sub-step's chord. Its smallest value has a closed form,
   :math:`s^* = \mathrm{clamp}(-d_0 \cdot \dot d / \lVert \dot d \rVert^2, 0, h)`.
   If the miss distance :math:`\lVert d(s^*) \rVert` is within the kill radius
   (the ``combat_range`` of the projectile's effector), the outcome is decided:
   guidance stops, and the step ends with the missile *riding along with the
   target* at the miss vector, :math:`R_T(dt) + d(s^*)`. The engagement at the
   next step boundary then sees the actual miss distance. The terminal snap is
   the special case :math:`d = 0`. Velocity stays as at the closest approach.
7. **Bookkeeping.** ``travelled_dist`` grows by the straight-line distance
   (chord) between the positions at the start and the end of the step (see
   `Design decisions`_). ``velocity`` is the missile's
   velocity at the end of the step. ``point`` is converted back to geodetic
   coordinates.

Engagement is unchanged: ``_get_firing_effectors`` fires the projectile's
``DirectFireEffector`` at the track's position at :math:`t` if it lies within
``combat_range`` and in line of sight; the shot destroys the missile.

Why terminal snap, closest-approach check and sub-steps are needed
------------------------------------------------------------------

The simulation step is 1 s in all scenarios, while a typical interceptor flies
at 1200 m/s and has a kill radius (``combat_range`` of its effector) of the
order of 100 m. Three consequences:

- **Step-over.** A missile moving 1200 m per step jumps over a 100 m sphere
  around the target. The kill is checked only at the step boundaries (see
  "Fight before updating the world" in ``Simulator.advance``), so the missile
  must *be* at the target's position at a step boundary. The terminal snap puts
  it there, at the position the next kill check will use.
- **Passes between step boundaries.** The snap only works if the target's
  end-of-step position is within reach. A pass close to a fast target in the
  middle of a step (e.g. 0.12 m from a 2000 m/s target) is physically a hit,
  but invisible at both step boundaries. The swept closest-approach check
  finds it. Sampling at sub-step boundaries is not enough: at 2000 m/s
  relative speed the two move 100 m relative to each other per 0.05 s
  sub-step, so the minimum is computed in closed form in between. Once the
  outcome is decided, guidance stops, which also avoids the meaningless
  turn commands of :math:`\omega \to \infty` at the closest approach.
- **Discrete PN instability.** PN is stable only if the guidance period is much
  shorter than the time to go divided by the effective navigation ratio. With
  one guidance update per second, the missile oscillates during the last few
  seconds. Sub-steps of ``guidance_period`` (default 0.05 s) remove this. Each
  sub-step is a handful of vector operations, which is computationally cheap.

Parameters
----------

.. list-table::
   :header-rows: 1

   * - Field
     - Unit
     - Default
     - Meaning
   * - ``speed``
     - m/s
     - (required)
     - Constant speed of the missile, > 0.
   * - ``max_dist``
     - m
     - (required)
     - Distance the missile can fly before it self-destructs.
   * - ``navigation_gain``
     - –
     - 4
     - :math:`G_1`, ≥ 0.
   * - ``guidance_period``
     - s
     - 0.05
     - Maximum guidance sub-step :math:`h_{\max}`, > 0.

On ``IndirectFireEffector`` the gain is ``projectile_navigation_gain`` (default
4) and is passed to each launched ``HomingSystem``, like ``projectile_speed``
and ``projectile_max_dist``. Existing scenarios stay valid.

Code structure
--------------

- ``theia.guidance`` (new): pure functions without side effects or coordinate
  conversions, operating on 3-vectors.

  - ``line_of_sight_rate(r_rel, v_rel) -> vector`` — :math:`\omega`.
  - ``proportional_navigation(r_rel, v_rel, v_missile, gain) -> vector`` —
    the acceleration command :math:`a`.
  - ``fly_arc(position, velocity, acceleration, h) -> (position, velocity)``
    — the constant-speed arc.
  - ``intercept_time(r_rel, v_target, speed) -> float | None`` —
    :math:`t_I` of the launch heading, ``None`` if there is none.
  - ``closest_approach(missile_offset, relative_velocity, duration) ->
    (t_closest, miss_vector)`` — :math:`s^*` and :math:`d(s^*)` of the swept
    closest-approach check. ``missile_offset`` is missile minus target
    (:math:`d_0`), ``relative_velocity`` missile minus target velocity
    (:math:`\dot d`), ``duration`` the sub-step length :math:`h`.

- ``HomingSystem`` keeps its public interface (``update``, ``on_event``,
  targets, firing effectors, suicide rules).

Design decisions
----------------

- **Pure PN, not true PN.** True PN commands acceleration perpendicular to the
  LOS with magnitude :math:`N' V_c \dot\lambda`; it changes the speed. Pure PN
  (perpendicular to :math:`V_M`) matches the constant-speed assumption and the
  formulation in :cite:`Siouris2004`.
- **ECEF, free flight.** Guidance works in ECEF like the rest of Theia. The
  missile is a point mass in three-dimensional free flight: without a command
  it moves in a straight line in ECEF, and it is not bound to the Earth's
  surface or to a geodetic path. (A straight line between two points on the
  surface dips below it by :math:`d^2 / (8 R_E)` half-way, e. g. 196 m at
  100 km and 1.8 km at 300 km. This is irrelevant for a missile steering
  towards a target in space, and there is no range limit from it.) What the
  model leaves out is listed under `Out of scope`_: gravity, drag, thrust and
  the Earth's rotation (ECEF is a rotating frame; the Coriolis acceleration is
  at most :math:`2 \Omega V \approx 0.18\,\mathrm{m/s^2}` at 1200 m/s). The
  flight is therefore the idealised constant-speed path, and for long flights
  of long-range interceptors the real ballistic arc and flight time differ
  from it.
- **Target state from the track, once per step.** The track (a fitted spline)
  is evaluated once per simulation step; sub-steps extrapolate linearly. This
  keeps the cost per sub-step constant and matches what a seeker would know.
- **Launch at the predicted intercept point, with the LOS as fallback.**
  Real fire control (e. g. Patriot) launches towards a predicted intercept
  point as well. Against a target that keeps its velocity the missile is on
  the collision course from the start, so PN has nothing to correct and the
  missile flies the shortest path. A launch along the LOS (a pursuit heading)
  would have to be corrected by PN, at the cost of a detour (about 2 % in a
  typical crossing engagement) that decides marginal engagements near
  maximum range. The track provides :math:`V_T`, and the closed-form solution
  costs a few operations once per missile. Alternatives not chosen: a fixed
  launcher orientation (e. g. vertical launch and pitch-over) is only
  meaningful with a turn limit and a boost phase, and midcourse guidance with
  fire-control updates is out of scope.
- **velocity is the instantaneous velocity.** Previously ``velocity`` was the
  step's displacement divided by ``dt``. Now it is the guidance state
  :math:`V_M`, always of magnitude ``speed``. Sensors see a constant speed.
- **Fuel is counted along the chord, not the arc.** ``travelled_dist`` grows
  by the distance between successive step positions, as before the rework.
  This keeps guidance (where the missile goes) separate from bookkeeping
  (``update`` computes the distance from the two positions). It needs no
  special case for the snap leg and no change if the motion model changes,
  and it equals the length of the trajectory as other components see it. The
  chord is shorter than the arc by a factor of about :math:`1 - \theta^2/24`,
  where :math:`\theta` is the turn angle within the step. Derivation: the
  missile flies a circular arc of radius :math:`\rho` through the angle
  :math:`\theta`, so the arc length is :math:`s = \rho\theta` and the chord is
  :math:`c = 2\rho \sin(\theta/2)`. With
  :math:`\sin x = x - x^3/6 + O(x^5)` and :math:`x = \theta/2`,

  .. math::

      \frac{c}{s} = \frac{\sin(\theta/2)}{\theta/2}
          = 1 - \frac{(\theta/2)^2}{6} + O(\theta^4)
          = 1 - \frac{\theta^2}{24} + O(\theta^4) .

  For typical PN turns
  (:math:`\theta \lesssim 0.1` rad per 1 s step) this is below 0.05 %, far
  below the accuracy of the constant-fuel-consumption model. Only hard turns
  after a miss (:math:`\theta \approx 1` rad, about 4 %) give the missile
  noticeably more range than ``max_dist``.
- **Miss behaviour.** After a miss the missile keeps flying under PN until
  the fuel is used up or the track disappears. This matches the documented
  behaviour "try to get as close as possible until it runs out of fuel".
  After an ordinary miss it turns back towards the target. After a very close
  pass just outside the kill radius, :math:`\omega` and hence the turn
  command become huge, and without a turn limit the missile leaves the pass
  in an essentially arbitrary direction; the result stays numerically sound.

Out of scope
------------

- Lateral acceleration limit (g-limit), autopilot lag, gravity, drag, boost
  phase, Earth rotation (Coriolis).
- Seeker model (noise, field of view, lock-on); the missile uses the
  assigned track as is.
- Terrain collision during flight.
- Exposing ``navigation_gain``/``guidance_period`` in the scenario editor.

Known limitations
-----------------

- **Target directly behind.** If the target is exactly behind the missile,
  :math:`\omega = 0` and PN commands nothing; the missile flies away. This
  cannot happen at launch (the missile is launched towards the predicted
  intercept point or the target), only after a miss with an exactly aligned
  geometry.
- **Snap ignores the turn limit.** The last leg can turn the missile by any
  angle. Without an acceleration limit this is consistent with the model.
- **Maneuvering targets.** The track is evaluated once per step, and the
  target is assumed to keep its velocity during the step. The terminal snap
  puts the missile at the position this assumption predicts for the end of the
  step, :math:`R_T + V_T\, dt`. A target that accelerates with
  :math:`a_T` (constant during the step) is really at

  .. math::

      R_T + V_T\, dt + \tfrac12 a_T\, dt^2 ,

  so right after the snap the missile is :math:`\tfrac12 \lVert a_T \rVert
  dt^2` away from it, and the engagement at the next step boundary sees this
  distance instead of zero. Example: a target flying a circle of radius
  :math:`\rho = 2000` m at :math:`v = 100` m/s accelerates sideways with
  :math:`a_T = v^2 / \rho = 5` m/s², which gives
  :math:`\tfrac12 \cdot 5 \cdot 1^2 = 2.5` m for :math:`dt = 1` s. This is
  small against a typical kill radius of 100 m. The error grows with
  :math:`dt^2`, so it matters only for much stronger maneuvers or longer steps.
- **Kill time and position are resolved to one step.** Whether a pass is a
  hit is decided correctly (within the accuracy of the track's linear
  extrapolation over one step, see above), but a hit that happens during a
  step is recorded at its end:

  - the kill time is up to ``dt`` late;
  - the target's position at the kill is where it is at the end of the step,
    up to :math:`\lVert V_T \rVert \cdot dt` away from where the pass happened:
    300 m for a 300 m/s cruise missile, 2 km for a 2000 m/s target at
    ``dt`` = 1 s;
  - the missile's last step ends with a jump of up to the same distance
    (riding along with the target).

  Analysts reading kill positions of fast targets should take this spatial
  uncertainty of speed × ``dt`` into account. It shrinks with the simulation
  step.
