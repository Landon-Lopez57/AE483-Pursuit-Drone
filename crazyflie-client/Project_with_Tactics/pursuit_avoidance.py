"""Fixed-altitude pursuit using the existing ellipsoidal velocity-obstacle test.

Search only feasible horizontal commands, rather than clipping a 3-D maneuver
later. Both measured and planned positions are checked. This is a sampled,
constant-velocity prediction, not a guarantee for arbitrary opponent motion.

Aggression scheduling (see AggressionProfile in match_config.py):
  * The keep-out radius, VO horizon and follow distance are never reduced below
    their MatchConfig values. Scheduling only ADDS caution near the runner.
  * The aggression level only acts far from the runner (higher gain at large
    tracking error, aiming ahead of the runner). Both fade out as it gets close.
  * Near the runner: lower gain, a "trail" mode in the scoring band, a side
    waypoint when the pursuer is in front of the runner, a longer VO horizon
    when closing fast, a larger margin when the runner is maneuvering (from
    its attitude), and slowing down when the pursuer itself is saturated.

Mid-flight decisions (tactics.py, TacticsProfile in match_config.py):
  * When the pursuer is stuck in one pattern (circling the runner, hovering in one
    spot, or no time on the runner's tail for a while), a short maneuver replaces
    the target point: cut across the runner's arc, swing round the other way,
    break off outward, or brake. Only the TARGET changes; every safety check
    below still filters the velocity.
  * Escape: if lag has carried the pursuer inside the margin zone (envelopes still
    apart), every velocity is in the VO and it would freeze. In that case only,
    the velocities that open the gap fastest are allowed (status 'escaping').
  * Works whether or not the other drone uses tactics.
"""

from pathlib import Path
import sys
import numpy as np
from match_config import CONFIG, AGGRESSION, TACTICS
from tactics import TacticalPlanner
from tracking import trailing_point

# Use the copy in this folder (identical to collision-avoidance/ and src/ae483/ as of 2026-12-05)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collision_avoidance2 import VOParams, in_velocity_obstacle, normalized_separation

GRAVITY = 9.81


def body_z_axis(quaternion):
    """World-frame direction of the body z (thrust) axis from [qx, qy, qz, qw].
    Returns None if the quaternion is missing or invalid."""
    if quaternion is None:
        return None
    q = np.asarray(quaternion, float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-6:
        return None
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])


def tilt_degrees(quaternion):
    """Angle between the body z axis and vertical, or None."""
    zb = body_z_axis(quaternion)
    return None if zb is None else float(np.degrees(np.arccos(np.clip(zb[2], -1.0, 1.0))))


def horizontal_acceleration(quaternion):
    """Approximate horizontal acceleration of a hovering quadrotor from its tilt:
    thrust ~ m*g along body z, so a_xy ~ g * z_b[:2] / z_b[2]. None if invalid."""
    zb = body_z_axis(quaternion)
    if zb is None or zb[2] < 0.5:      # more than 60 deg tilt: do not trust it
        return None
    return GRAVITY * zb[:2] / zb[2]


class PursuitAvoidance:
    def __init__(self, position, box_min=None, box_max=None, height=None,
                 period=None, max_step=None, follow_distance=None, config=CONFIG,
                 aggression=AGGRESSION, level=None, tactics=TACTICS, tactics_seed=0,
                 use_tactics=None, use_escape=None):
        self.config = config
        self.aggr = aggression
        # level can be overridden (e.g. from a --aggression command-line flag)
        self.level = float(np.clip(aggression.level if level is None else level, 0.0, 1.0))
        self.height = config.height if height is None else height
        self.period = config.period if period is None else period
        speed = config.horizontal_speed
        if max_step is not None:
            speed = min(speed, max_step / self.period)
        self.params = VOParams(R_i=config.radius, R_j=config.radius,
            margin=config.margin, tau=config.horizon, v_max=speed,
            a_max=config.horizontal_acceleration, dt=self.period,
            z_stretch=config.vertical_radius / config.radius)
        # Base (minimum) values. Scheduling never goes below these.
        self.base_margin = self.params.margin
        self.base_tau = self.params.tau
        self.follow_distance = config.follow_distance if follow_distance is None else follow_distance
        self.lower = config.lower if box_min is None else np.asarray(box_min, float)
        self.upper = config.upper if box_max is None else np.asarray(box_max, float)
        if not self.lower[2] <= self.height <= self.upper[2]:
            raise ValueError('Tracking height is outside the flight box')
        self.sp = self.point(position)
        self.sp[2] = self.height
        if np.any(self.sp < self.lower) or np.any(self.sp > self.upper):
            raise ValueError('Initial command is outside the flight box')
        self.v_cmd = np.zeros(3)
        angles = np.linspace(0, 2*np.pi, config.candidate_directions, endpoint=False)
        self.directions = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        self.last_reason = ''
        # Scheduling state
        self.mode = 'chase'            # 'chase', 'trail' or 'front'
        self.front_side = None         # unit 2-vector chosen when entering 'front'
        self.a_runner = np.zeros(2)    # filtered runner acceleration from attitude
        self.margin_extra = 0.0
        self.last_info = {}
        # Mid-flight decisions to break stalemates such as circling (see tactics.py)
        from dataclasses import replace
        if use_tactics is not None:
            tactics = replace(tactics, enabled=bool(use_tactics))
        if use_escape is not None:
            tactics = replace(tactics, escape_enabled=bool(use_escape))
        self.tactics = TacticalPlanner(tactics, self.period, self.lower, self.upper, seed=tactics_seed)

    def point(self, value, velocity=False):
        value = np.asarray(value, float)
        return np.array([value[0], value[1], value[2] if len(value) >= 3
                         else (0.0 if velocity else self.height)])

    # ------------------------------------------------------------------
    # Scheduling helpers

    def _update_runner_accel(self, runner_attitude):
        A = self.aggr
        a = horizontal_acceleration(runner_attitude) if A.use_runner_attitude else None
        if a is None:
            # No attitude: let the estimate decay toward zero
            self.a_runner *= (1.0 - A.accel_filter)
            return
        n = np.linalg.norm(a)
        if n <= A.accel_deadband:
            a = np.zeros(2)
        else:
            a = a * (min(n, A.accel_cap) - A.accel_deadband) / n
        self.a_runner = A.accel_filter * a + (1.0 - A.accel_filter) * self.a_runner

    def _update_margin(self, pi, pj):
        """Inflate the margin by the runner's maneuvering, but only into free
        space: never so much that the current plan or position is already
        inside the new zone (that would leave no feasible command)."""
        A = self.aggr
        want = min(A.margin_per_accel * np.linalg.norm(self.a_runner), A.margin_extra_max)
        base_R = self.params.R_i + self.params.R_j + self.base_margin
        d_now = min(np.linalg.norm(self.sp[:2] - pj[:2]), np.linalg.norm(pi[:2] - pj[:2]))
        room = max(0.0, d_now - base_R - 0.02)
        # grow slowly (0.05 m/s), shrink at once, never below the base margin
        grown = self.margin_extra + 0.05 * self.period
        self.margin_extra = max(0.0, min(want, room, grown))
        self.params.margin = self.base_margin + self.margin_extra

    def _update_mode(self, d, angle):
        A, C = self.aggr, self.config
        in_band = C.scoring_min <= d <= C.scoring_max and angle <= A.trail_enter_angle
        in_wide = A.trail_exit_min <= d <= A.trail_exit_max and angle <= A.trail_exit_angle
        if self.mode == 'front':
            if angle < A.front_exit_angle:
                self.mode, self.front_side = 'chase', None
        elif angle > A.front_enter_angle:
            self.mode = 'front'
        elif self.mode == 'trail':
            if not in_wide:
                self.mode = 'chase'
        elif in_band:
            self.mode = 'trail'

    def _speed_scale(self, pi, own_attitude):
        """< 1 when the pursuer lags its plan or is tilting hard."""
        A, C = self.aggr, self.config
        lag = np.linalg.norm(self.sp[:2] - pi[:2])
        s_lag = np.interp(lag, [A.lag_backoff_start * C.max_lead, C.max_lead],
                          [1.0, A.lag_backoff_min])
        tilt = tilt_degrees(own_attitude)
        s_tilt = 1.0 if tilt is None else np.interp(
            tilt, [A.tilt_backoff_start, A.tilt_backoff_full], [1.0, A.tilt_backoff_min])
        return float(min(s_lag, s_tilt))

    # ------------------------------------------------------------------

    def step(self, position, velocity, runner, runner_velocity, direction,
             runner_attitude=None, own_attitude=None):
        """runner_attitude / own_attitude: optional mocap quaternions [qx, qy, qz, qw]."""
        A, C = self.aggr, self.config
        target = np.clip(trailing_point(runner, np.asarray(direction), self.follow_distance),
                         self.lower[:2], self.upper[:2])
        self.last_reason = ''
        if any(v is None or not np.all(np.isfinite(v))
               for v in (position, velocity, runner, runner_velocity, direction)):
            self.last_reason = 'Missing or invalid state'
            return self.sp.copy(), target, 'stop'
        pi, pj = self.point(position), self.point(runner)
        vi, vj = self.point(velocity, True), self.point(runner_velocity, True)
        direction = np.asarray(direction, float)[:2]

        # --- Runner acceleration from attitude, and margin inflation ---
        self._update_runner_accel(runner_attitude)
        self._update_margin(pi, pj)
        a_j = np.r_[self.a_runner, 0.0]

        if normalized_separation(pi, pj, self.params) <= 1.0:
            self.last_reason = 'Measured envelopes overlap or touch'
            return self.sp.copy(), target, 'stop'

        # --- Geometry: distance, angle off the runner's tail, closing speed ---
        relative = pj[:2] - pi[:2]           # pursuer -> runner
        distance = np.linalg.norm(relative)
        behind = -relative                    # runner -> pursuer
        cos_a = behind @ (-direction) / max(distance, 1e-12)
        angle = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        closing_speed = float(relative @ (vi[:2] - vj[:2]) / max(distance, 1e-12))
        self._update_mode(distance, angle)

        # --- VO horizon: longer (never shorter) when closing fast ---
        self.params.tau = self.base_tau + A.tau_extra_max * float(
            np.clip(closing_speed / A.closing_speed_ref, 0.0, 1.0))

        # --- Target point ---
        lead = 0.0
        if self.mode == 'chase':
            lead = self.level * A.lead_time_max * float(np.interp(
                distance, [A.lead_zero_distance, A.lead_full_distance], [0.0, 1.0]))
        pj_aim = pj[:2] + vj[:2] * lead + 0.5 * self.a_runner * lead ** 2
        if self.mode == 'front':
            if self.front_side is None:
                # Stay on the side we are already on; if dead ahead, go to our right.
                left = np.array([-direction[1], direction[0]])
                lateral = float(behind @ left)
                if abs(lateral) > 0.05:
                    self.front_side = np.sign(lateral) * left
                else:
                    right = np.array([relative[1], -relative[0]])
                    self.front_side = right / max(np.linalg.norm(right), 1e-12)
            target = (pj_aim - A.side_setback * direction
                      + (self.params.R + A.side_clearance) * self.front_side)
        else:
            target = trailing_point(pj_aim, direction, self.follow_distance)
        target = np.clip(target, self.lower[:2], self.upper[:2])

        # --- Tactical override (stalemate breaking): replaces the target point only ---
        override = self.tactics.update(pi, pj, vj, direction, self.mode, distance, self.params.R)
        if override is not None:
            target = override['target']

        # --- Gain schedule ---
        error = np.linalg.norm(target - pi[:2])
        gain_far = C.tracking_gain + self.level * (A.gain_far_max - C.tracking_gain)
        gain = float(np.interp(error, [A.gain_error_near, A.gain_error_far], [A.gain_near, gain_far]))
        if self.mode == 'trail':
            gain = A.gain_near
        if override is not None:
            gain = override['gain']
        if distance < A.near_runner_distance:
            gain = min(gain, C.tracking_gain)

        feedforward = vj if override is None or override['feedforward'] else np.zeros(3)
        desired = feedforward + gain * (np.r_[target, self.height] - pi)
        desired[2] = 0
        # Establish a consistent passing side before the lagging plant reaches
        # the encounter. Both drones choose their own right in a head-on approach.
        # Triggered by distance (original) OR by time-to-contact (earlier when fast).
        closing = np.dot(relative, vi[:2]-vj[:2]) > 0.0
        time_to_contact = ((distance - self.params.R) / closing_speed
                           if closing_speed > 1e-6 else np.inf)
        if (closing and (distance < C.passing_distance or time_to_contact < A.passing_time)
                and in_velocity_obstacle(desired[None, :], pi, pj, vj, self.params)[0]):
            right = np.array([relative[1], -relative[0], 0.0]) / max(distance, 1e-12)
            desired += C.passing_speed * right

        # --- Back off when saturated (lagging the plan or tilting hard) ---
        speed_scale = self._speed_scale(pi, own_attitude)
        if override is not None:
            speed_scale = min(speed_scale, override['speed_scale'])
        v_cap = self.params.v_max * speed_scale
        desired *= min(1., v_cap / max(np.linalg.norm(desired), 1e-12))

        delta = desired - self.v_cmd
        radius = self.params.a_max * self.period
        preferred = self.v_cmd + delta * min(1., radius / max(np.linalg.norm(delta), 1e-12))
        radii = radius * np.arange(1, C.candidate_shells+1) / C.candidate_shells
        candidates = np.vstack((preferred, self.v_cmd, np.zeros(3),
            (radii[:, None, None] * self.directions).reshape(-1, 3) + self.v_cmd))
        next_sp = self.sp + candidates * self.period
        feasible = ((np.linalg.norm(candidates, axis=1) <= self.params.v_max + 1e-10)
            & (np.linalg.norm(candidates-self.v_cmd, axis=1) <= radius+1e-10)
            & np.all(next_sp >= self.lower-1e-10, axis=1)
            & np.all(next_sp <= self.upper+1e-10, axis=1)
            & (np.linalg.norm(next_sp-pi, axis=1) <= C.max_lead+1e-10))
        # Use the existing VO geometry from both the drone and the planned point.
        safe = feasible & ~in_velocity_obstacle(candidates, pi, pj, vj, self.params)
        safe &= ~in_velocity_obstacle(candidates, self.sp, pj, vj, self.params)
        # One-step ellipsoid guard, including the opponent's predicted displacement.
        safe &= normalized_separation(next_sp, pj+vj*self.period,
                                      self.params, include_margin=True) >= 1.0
        # Extra (optional) check: also avoid the runner's PREDICTED velocity from
        # its attitude. Dropped if it would leave no option, so it never causes a stop.
        predicted_used = False
        if np.any(a_j):
            vj_pred = vj + a_j * A.predict_time
            safe_pred = safe & ~in_velocity_obstacle(candidates, pi, pj, vj_pred, self.params)
            if safe_pred.any():
                safe, predicted_used = safe_pred, True

        self.last_info = {
            'mode': self.mode, 'gain': gain, 'tau': self.params.tau,
            'margin': self.params.margin, 'lead_time': lead, 'speed_scale': speed_scale,
            'runner_accel': [float(x) for x in self.a_runner], 'angle_off_tail': angle,
            'closing_speed': closing_speed, 'predicted_vo': predicted_used,
            **self.tactics.info(),
        }
        escaping = False
        if not safe.any():
            # Escape: once lag has carried us INSIDE the margin zone (envelopes not touching,
            # that was checked above), the VO marks every velocity as a collision, even
            # flying straight away, so both drones freeze and land. Here, and only here,
            # accept a velocity that opens the gap at a minimum rate. Box and max_lead
            # limits still apply.
            T = self.tactics.P
            inside = (normalized_separation(pi, pj, self.params, include_margin=True) < 1.0
                      or normalized_separation(self.sp, pj, self.params, include_margin=True) < 1.0)
            if T.escape_enabled and inside:
                away = pi[:2] - pj[:2]
                away /= max(np.linalg.norm(away), 1e-12)
                opening = (candidates[:, :2] - vj[:2]) @ away
                # The acceleration limit may not allow opening the gap in one step, so take the
                # feasible velocities that open it fastest (or at least close it slowest), as
                # long as that beats what we are doing now, or already opens at the minimum rate.
                if feasible.any():
                    best = float(np.max(opening[feasible]))
                    now = float((self.v_cmd[:2] - vj[:2]) @ away)
                    if best >= T.escape_min_opening or best > now + 1e-6:
                        escape = feasible & (opening >= best - T.escape_tolerance)
                    else:
                        escape = np.zeros_like(feasible)
                else:
                    escape = feasible
                if escape.any():
                    safe, escaping = escape, True
            if not escaping:
                self.last_reason = 'No feasible horizontal velocity outside the velocity obstacle'
                return self.sp.copy(), target, 'stop'
            self.last_reason = 'Inside margin zone: escaping'
            self.last_info['escaping'] = True
        # Small consistent right-side preference breaks head-on symmetry.
        toward = pj[:2] - pi[:2]
        right = np.array([toward[1], -toward[0], 0.0])
        right /= max(np.linalg.norm(right), 1e-12)
        cost = np.sum((candidates-desired)**2, axis=1) - C.side_preference*(candidates @ right)
        if escaping:
            # open the gap first, still leaning toward where we wanted to go
            cost = cost - self.tactics.P.escape_weight * ((candidates[:, :2] - vj[:2]) @ away)
        k = int(np.argmin(np.where(safe, cost, np.inf)))
        self.v_cmd = candidates[k].copy()
        self.sp = next_sp[k].copy()
        return self.sp.copy(), target, ('escaping' if escaping else
                                        'free' if k == 0 else 'avoiding')
