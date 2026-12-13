"""Milestone 2 operating limits"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MatchConfig:
    arena_half_width: float = 2.3
    boundary_inset: float = 0.15
    altitude_min: float = 0.0
    altitude_max: float = 1.0
    height: float = 0.5
    horizontal_speed: float = 0.4
    vertical_speed: float = 0.3
    horizontal_acceleration: float = 1.5
    vertical_acceleration: float = 0.5
    radius: float = 0.15
    vertical_radius: float = 0.0381
    follow_distance: float = 0.5
    duration: float = 10.0
    scoring_min: float = 0.3
    scoring_max: float = 0.6
    scoring_angle_degrees: float = 15.0
    # Tuning assumptions, not measured hardware limits or report requirements.
    period: float = 0.05
    horizon: float = 2.0
    margin: float = 0.1
    tracking_gain: float = 1.5
    passing_distance: float = 1.5
    passing_speed: float = 0.4
    side_preference: float = 0.015
    max_lead: float = 0.35
    velocity_filter_time: float = 0.28
    heading_min_speed: float = 0.01
    candidate_directions: int = 180
    candidate_shells: int = 6

    @property
    def lower(self):
        b = self.arena_half_width - self.boundary_inset
        return np.array([0, -b, self.altitude_min])

    @property
    def upper(self):
        b = self.arena_half_width - self.boundary_inset
        return np.array([-2*b, b, self.altitude_max])


CONFIG = MatchConfig()


@dataclass(frozen=True)
class AggressionProfile:
    """How hard the pursuer pushes, as one number plus fixed safety settings.

    Rule for every setting here: it may only make the pursuer MORE careful near
    the runner. Nothing below lowers the keep-out radius (radius + margin),
    the VO horizon, or follow_distance below their MatchConfig values. The
    level only changes behaviour when the pursuer is far from the runner.

    level = 0 gives the original far-field behaviour (gain = tracking_gain, no
    lead); level = 1 is the most aggressive far-field behaviour.
    """
    level: float = 0.5

    # -- Gain schedule (on the distance from the pursuer to its target point) --
    gain_near: float = 1.0          # gain when the target error is small (<= tracking_gain)
    gain_far_max: float = 2.5       # gain at large error when level = 1
    gain_error_near: float = 0.10   # m: error at/below which gain_near applies
    gain_error_far: float = 0.35    # m: error at/above which the far gain applies
    near_runner_distance: float = 0.75  # m: closer than this, gain never exceeds tracking_gain

    # -- Aim ahead of the runner (far only) --
    lead_time_max: float = 0.6      # s of runner prediction when level = 1
    lead_full_distance: float = 2.0  # m: full lead at/above this runner distance
    lead_zero_distance: float = 1.0  # m: no lead at/below this runner distance

    # -- Scoring-band "trail" mode (match the runner, no lead, low gain) --
    trail_enter_angle: float = 15.0   # deg; enter when inside scoring band and angle
    trail_exit_angle: float = 25.0    # deg; leave when outside this wider band
    trail_exit_min: float = 0.25      # m
    trail_exit_max: float = 0.70      # m

    # -- Pursuer in FRONT of the runner: go around through a side waypoint --
    front_enter_angle: float = 100.0  # deg off the runner's tail
    front_exit_angle: float = 80.0
    side_clearance: float = 0.30      # m beyond the keep-out radius
    side_setback: float = 0.20        # m behind the runner along its travel direction

    # -- Closing-speed scheduling (only ever adds caution) --
    tau_extra_max: float = 0.5        # s added to the VO horizon when closing fast
    closing_speed_ref: float = 0.6    # m/s closing speed that earns the full extra
    passing_time: float = 2.0         # s; also side-step when time-to-contact is below this

    # -- Runner attitude -> acceleration estimate --
    use_runner_attitude: bool = True
    accel_filter: float = 0.3         # low-pass weight on each new sample
    accel_deadband: float = 0.3       # m/s^2 (about 1.75 deg tilt, hides mocap bias)
    accel_cap: float = 2.0            # m/s^2
    margin_per_accel: float = 0.02    # m of extra margin per m/s^2
    margin_extra_max: float = 0.04    # m
    predict_time: float = 0.3         # s; also avoid the runner's predicted velocity

    # -- Back off when the pursuer itself is saturated --
    lag_backoff_start: float = 0.6    # fraction of max_lead where slowing starts (cruise lag is ~0.2 m)
    lag_backoff_min: float = 0.3      # speed scale at max_lead
    tilt_backoff_start: float = 12.0  # deg
    tilt_backoff_full: float = 20.0   # deg
    tilt_backoff_min: float = 0.5     # speed scale at tilt_backoff_full


AGGRESSION = AggressionProfile()

@dataclass(frozen=True)
class TacticsProfile:
    """Mid-flight decisions that break stalemates (see tactics.py).

    These only change WHERE the pursuer aims for a few seconds. The velocity
    obstacle, keep-out radius, box limits and max_lead are not affected.
    Set enabled = False (or pass --no-tactics) to turn the maneuvers off, and
    escape_enabled = False (or --no-escape) to turn the escape off.
    """
    enabled: bool = True

    # -- Stalemate detection (only while NOT in 'trail' mode) --
    engage_distance: float = 1.5      # m: only look for stalemates closer than this
    circle_window: float = 3.0        # s
    circle_turn_deg: float = 150.0    # deg the bearing must rotate in circle_window (real orbit in
                                      # TrackAndAvoid.json: a steady ~70 deg/s, so ~210 deg in 3 s)
    max_trail_fraction: float = 0.2   # circling only counts if trail mode < this share of the window
    loiter_window: float = 4.0        # s
    loiter_radius: float = 0.15       # m: "stayed in one spot"
    stall_time: float = 8.0           # s with no trail mode at all -> try something

    # -- Tactic choice: (name, weight). Order is random per drone, weighted. --
    # Default from the two-drone simulation vs. the old logic (own / opponent seconds in region):
    # extend alone 10.5 / 3.4, cut 8.3 / 1.0, reverse 8.0 / 1.5, brake 8.2 / 7.5 (brake mostly hands
    # the opponent free time, so it is off by default).
    weights: tuple = (('cut', 2.0), ('extend', 3.0), ('reverse', 1.0), ('brake', 0.0))
    time_jitter: float = 0.25         # +/- fraction of random variation in each tactic's duration
    cooldown_time: float = 1.5        # s of normal pursuit after a tactic before another may start
    min_tactic_time: float = 0.5      # s before 'reached the tail' may end a tactic
    tactic_gain: float = 1.5          # tracking gain while a tactic runs (capped near runner)

    # cut: aim along the runner's predicted arc
    cut_time: float = 2.5
    cut_lead_time: float = 1.0        # s of arc prediction
    cut_follow_distance: float = 0.45 # m behind the predicted point
    # reverse: go round the runner against the current rotation
    reverse_time: float = 2.5
    reverse_angle: float = 120.0      # deg the target leads us round (against the spin)
    reverse_clearance: float = 0.25   # m beyond the keep-out radius
    # extend: break off outward then re-engage
    extend_time: float = 2.0
    extend_distance: float = 1.0      # m
    # brake: hold the spot at low speed so a lagging opponent overshoots
    brake_time: float = 1.2
    brake_speed_scale: float = 0.3

    # -- Escape when already inside the margin zone (see PursuitAvoidance.step) --
    # Without it, two drones that lag into each other's margin zone both freeze, because
    # every velocity (even straight away) counts as inside the velocity obstacle.
    escape_enabled: bool = True
    escape_min_opening: float = 0.05  # m/s: opening rate that is always good enough
    escape_weight: float = 1.0        # preference for opening the gap faster
    escape_tolerance: float = 0.02    # m/s: candidates within this of the fastest opening are allowed

    # -- Runner turn-rate estimate --
    min_speed_for_turn: float = 0.1   # m/s
    omega_filter: float = 0.2         # low-pass weight per sample
    omega_max: float = 3.0            # rad/s
    assumed_speed: float = 0.3        # m/s used for prediction when the runner is slow


TACTICS = TacticsProfile()
