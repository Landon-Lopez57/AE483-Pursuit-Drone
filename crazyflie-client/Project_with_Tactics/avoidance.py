"""Collision avoidance between the pursuer and the runner.

Implements the scheme described in collision_avoidance_sim2.ipynb:

* Each drone has an axis-aligned ellipsoidal envelope (semi-axes a = b = R_i,
  c = z_stretch * R_i). For two aligned ellipsoids the pairwise keep-out shape
  is an ellipsoid with semi-axes (R_i + R_j) * (1, 1, z_stretch). Dividing z by
  z_stretch turns it into a sphere, so all checks are done in that "scaled"
  space.
* q = scaled distance / (R_i + R_j). The envelopes overlap when q < 1.
* Velocity obstacle (VO): pick the velocity closest to the desired one that
  (a) is reachable in one step under a_max, (b) is under v_max, and (c) does
  not reach the defended zone (envelope + margin) within tau seconds.
  Vertical deviations cost vz_weight times more, so the pursuer prefers to
  dodge sideways rather than over/under the runner (downwash).
* Envelope filter: a hard backstop with no look-ahead. If the next setpoint
  would land inside the defended zone, it is pushed back onto its surface.
* The defended zone is inflated by the current tracking error
  (|setpoint - measured position|, capped at max_lead), because the real drone
  lags its setpoint.
"""

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class VOParams:
    R_i: float = 0.0762      # pursuer envelope, horizontal semi-axis (m)
    R_j: float = 0.0762      # runner envelope, horizontal semi-axis (m)
    z_stretch: float = 0.5   # vertical / horizontal semi-axis ratio
    margin: float = 0.02     # extra buffer beyond q = 1 (m)
    vz_weight: float = 10.0  # cost multiplier on vertical velocity deviation
    tau: float = 2.0         # VO prediction horizon (s)
    v_max: float = 0.5       # speed limit (m/s)
    a_max: float = 1.25      # acceleration limit (m/s^2)
    dt: float = 0.1          # control period (s)

    @property
    def R(self):
        """Horizontal radius of the defended zone (envelope + margin)."""
        return self.R_i + self.R_j + self.margin

    @property
    def pair_axes(self):
        s = self.R_i + self.R_j
        return s, s, self.z_stretch * s

    def to_dict(self):
        return asdict(self)


def _scale(P, v):
    v = np.asarray(v, dtype=float)
    return np.array([v[0], v[1], v[2] / P.z_stretch])


def _unscale(P, v):
    return np.array([v[0], v[1], v[2] * P.z_stretch])


def normalized_separation(p_i, p_j, P):
    """q: < 1 means the two envelopes overlap."""
    r = _scale(P, np.asarray(p_i, float) - np.asarray(p_j, float))
    return np.linalg.norm(r) / (P.R_i + P.R_j)


def time_to_collision(p_i, p_j, v_i, v_j, P, R):
    """Time until the scaled relative path enters a sphere of radius R.

    Returns 0 if already inside and not moving outward, inf if never.
    """
    r = _scale(P, np.asarray(p_i, float) - np.asarray(p_j, float))
    w = _scale(P, np.asarray(v_i, float) - np.asarray(v_j, float))
    c = r @ r - R * R
    b = 2.0 * (r @ w)
    if c < 0.0:
        return np.inf if b > 0.0 else 0.0
    a = w @ w
    if a < 1e-12 or b >= 0.0:
        return np.inf
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:
        return np.inf
    return (-b - np.sqrt(disc)) / (2.0 * a)


class AvoidanceController:
    """Turns a desired velocity into a safe next setpoint.

    mode: 'none', 'vo', 'envelope', or 'both' (VO, then envelope backstop).
    """

    def __init__(self, P, mode='both', inflate_for_tracking_error=True,
                 max_lead=0.1, samples=9):
        if mode not in ('none', 'vo', 'envelope', 'both'):
            raise ValueError(f'Unknown avoidance mode: {mode}')
        self.P = P
        self.mode = mode
        self.inflate = inflate_for_tracking_error
        self.max_lead = max_lead
        self.v_prev = np.zeros(3)
        # Offsets that fill a ball of radius 1, used to sample reachable velocities.
        g = np.linspace(-1.0, 1.0, samples)
        cube = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
        self._ball = cube[np.linalg.norm(cube, axis=1) <= 1.0]

    def defended_radius(self, setpoint, p_measured):
        R = self.P.R
        if self.inflate and p_measured is not None:
            lead = np.linalg.norm(np.asarray(setpoint, float) - np.asarray(p_measured, float))
            R += min(lead, self.max_lead)
        return R

    def _limit(self, v):
        speed = np.linalg.norm(v)
        return v * (self.P.v_max / speed) if speed > self.P.v_max else v

    def _vo_velocity(self, p_plan, p_j, v_j, v_des, R):
        P = self.P
        dv_max = P.a_max * P.dt
        # First try the desired velocity, limited to what is reachable.
        dv = v_des - self.v_prev
        n = np.linalg.norm(dv)
        v_try = self._limit(self.v_prev + (dv * dv_max / n if n > dv_max else dv))
        if time_to_collision(p_plan, p_j, v_try, v_j, P, R) > P.tau:
            return v_try, 'free'

        candidates = np.vstack([v_try, self.v_prev + dv_max * self._ball, np.zeros(3)])
        speeds = np.linalg.norm(candidates, axis=1)
        candidates = candidates[speeds <= P.v_max + 1e-9]
        ttc = np.array([time_to_collision(p_plan, p_j, v, v_j, P, R) for v in candidates])
        safe = ttc > P.tau
        if np.any(safe):
            d = candidates[safe] - v_des
            cost = d[:, 0] ** 2 + d[:, 1] ** 2 + P.vz_weight * d[:, 2] ** 2
            return candidates[safe][np.argmin(cost)], 'avoiding'
        # Cornered: every reachable velocity collides within tau. Delay it as
        # long as possible and let the envelope filter keep the setpoint out.
        return candidates[np.argmax(ttc)], 'cornered'

    def _envelope_filter(self, p_plan, p_next, p_j, R):
        P = self.P
        r = _scale(P, p_next - p_j)
        dist = np.linalg.norm(r)
        if dist >= R:
            return p_next, False
        if dist < 1e-9:
            r = _scale(P, p_plan - p_j)
            dist = np.linalg.norm(r)
            if dist < 1e-9:
                r, dist = np.array([1.0, 0.0, 0.0]), 1.0
        return p_j + _unscale(P, R * r / dist), True

    def step(self, p_plan, v_des, p_j, v_j=None, p_measured=None):
        """Return (next setpoint, status).

        p_plan     current setpoint (3,)
        v_des      velocity the tracking logic wants (3,)
        p_j, v_j   runner position and velocity (3,)
        p_measured pursuer's measured position, for tracking-error inflation
        """
        P = self.P
        p_plan = np.asarray(p_plan, float)
        p_j = np.asarray(p_j, float)
        v_j = np.zeros(3) if v_j is None else np.asarray(v_j, float)
        v_des = self._limit(np.asarray(v_des, float))
        R = self.defended_radius(p_plan, p_measured)

        status = 'free'
        v = v_des
        if self.mode in ('vo', 'both'):
            v, status = self._vo_velocity(p_plan, p_j, v_j, v_des, R)
        p_next = p_plan + v * P.dt
        if self.mode in ('envelope', 'both'):
            p_next, filtered = self._envelope_filter(p_plan, p_next, p_j, R)
            if filtered:
                status = 'filtered'
        self.v_prev = (p_next - p_plan) / P.dt
        return p_next, status
