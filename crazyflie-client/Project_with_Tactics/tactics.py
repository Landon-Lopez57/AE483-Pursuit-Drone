"""Mid-flight decisions that break stalemates (mainly two pursuers circling each other).

Why this exists: both drones run the same pursuit law, each aiming at a point behind the
other. With the velocity obstacle keeping them ~0.5 m apart, the symmetric solution is a
steady orbit: in TrackAndAvoid.json the drones circled 6.9 times in 37 s at d ~= 0.52 m
and neither ever reached the scoring region.

What it does: a small state machine watches the geometry and, when the pursuer has been
stuck in one pattern for too long, overrides the TARGET POINT (and gain / speed) for a
couple of seconds with a different maneuver, then hands control back to normal pursuit.

  NORMAL --(stalemate detected)--> TACTIC --(time up or reached the tail)--> COOLDOWN --> NORMAL

Stalemates detected (each needs the pursuer to be OUT of 'trail' mode, i.e. not scoring):
  * circling   - bearing to the runner has rotated more than circle_turn_deg within
                 circle_window seconds
  * loitering  - the pursuer has stayed within loiter_radius of one spot for loiter_window
                 seconds (e.g. a stand-off where both drones hover facing each other)
  * no_progress- no time in 'trail' mode for stall_time seconds (catch-all)

Tactics (an override of the target point only):
  * cut     - aim at where the runner WILL be on its current arc (turn-rate prediction),
              i.e. cut across the inside of the circle instead of following it
  * reverse - swing around the runner the opposite way to the current rotation, so the
              orbit is broken and the runner has to turn around too
  * extend  - break off outward (away from the runner, biased toward open space), building
              distance and a new approach angle, then re-engage
  * brake   - hold position at reduced speed so a lagging opponent overshoots

SAFETY: nothing here touches the velocity-obstacle check, the keep-out radius, the box
limits or max_lead. PursuitAvoidance still only accepts velocities that pass every check,
so a tactic can make the pursuer go somewhere different, never somewhere less safe.
The near-runner gain cap in PursuitAvoidance also still applies.

The two drones are given different seeds (from their rigid-body names) so they do not pick
the same tactic at the same instant, which would just recreate the symmetry.
"""
from collections import deque
import zlib
import numpy as np


def _rot(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _unit(v, fallback=None):
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array([1.0, 0.0]) if fallback is None else np.asarray(fallback, float)
    return np.asarray(v, float) / n


def seed_from_name(name):
    """Stable integer seed from a string (e.g. the rigid-body name)."""
    return zlib.crc32(str(name).encode()) & 0xFFFFFFFF


def predict_on_arc(p, v, omega, t):
    """Runner position and travel direction after t seconds of constant speed and turn rate."""
    p, v = np.asarray(p, float)[:2], np.asarray(v, float)[:2]
    if abs(omega) < 1e-3:
        return p + v * t, _unit(v)
    s, c = np.sin(omega * t), np.cos(omega * t)
    left = np.array([-v[1], v[0]])
    return p + (s * v + (1.0 - c) * left) / omega, _unit(_rot(v, omega * t))


class TacticalPlanner:
    def __init__(self, profile, period, lower, upper, seed=0):
        self.P = profile
        self.period = period
        self.lower = np.asarray(lower, float)[:2]
        self.upper = np.asarray(upper, float)[:2]
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.state = 'normal'          # 'normal', 'tactic' or 'cooldown'
        self.tactic = None
        self.trigger = None
        self.state_until = 0.0
        self.last_trail_t = 0.0
        self.anchor = None             # tactic-specific stored point / direction
        self.spin = 0.0                # +1 counter-clockwise, -1 clockwise
        n = int(round(max(profile.circle_window, profile.loiter_window) / period)) + 1
        self.hist = deque(maxlen=n)    # (t, bearing_unwrapped, own_xy, in_trail)
        self._bearing_prev = None
        self._bearing_unwrapped = 0.0
        self.runner_heading_prev = None
        self.omega = 0.0               # filtered runner turn rate (rad/s)
        self.queue = []                # tactics still to try in this stalemate
        self.history = []              # (t, tactic, trigger) for the log
        self.events = []               # new events since last read (for printing)

    # ------------------------------------------------------------------
    def _observe(self, pi, pj, vj, mode):
        P = self.P
        b = float(np.arctan2(pj[1] - pi[1], pj[0] - pi[0]))
        if self._bearing_prev is not None:
            db = (b - self._bearing_prev + np.pi) % (2 * np.pi) - np.pi
            self._bearing_unwrapped += db
        self._bearing_prev = b
        in_trail = mode == 'trail'
        if in_trail:
            self.last_trail_t = self.t
        self.hist.append((self.t, self._bearing_unwrapped, pi[:2].copy(), in_trail))

        # Runner turn rate from its velocity heading (only when it is really moving)
        if np.linalg.norm(vj[:2]) > P.min_speed_for_turn:
            h = float(np.arctan2(vj[1], vj[0]))
            if self.runner_heading_prev is not None:
                dh = (h - self.runner_heading_prev + np.pi) % (2 * np.pi) - np.pi
                w = np.clip(dh / self.period, -P.omega_max, P.omega_max)
                self.omega += P.omega_filter * (w - self.omega)
            self.runner_heading_prev = h
        else:
            self.omega *= (1.0 - P.omega_filter)
            self.runner_heading_prev = None

    def _window(self, seconds):
        t0 = self.t - seconds
        w = [h for h in self.hist if h[0] >= t0]
        # only valid once the window is (nearly) full
        return w if w and w[0][0] <= t0 + 2 * self.period else []

    def _detect(self, distance):
        """Name of the stalemate, or None."""
        P = self.P
        if distance > P.engage_distance:
            return None
        w = self._window(P.circle_window)
        if w and sum(h[3] for h in w) / len(w) < P.max_trail_fraction:
            turned = w[-1][1] - w[0][1]
            if abs(turned) >= np.radians(P.circle_turn_deg):
                self.spin = float(np.sign(turned))
                return 'circling'
        w = self._window(P.loiter_window)
        if w and not any(h[3] for h in w):
            pts = np.array([h[2] for h in w])
            if np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)) <= P.loiter_radius:
                return 'loitering'
        if self.t - self.last_trail_t >= P.stall_time:
            return 'no_progress'
        return None

    def _next_tactic(self):
        if not self.queue:
            names = [k for k, wgt in self.P.weights if wgt > 0]
            wgts = np.array([wgt for k, wgt in self.P.weights if wgt > 0], float)
            if not names:
                return None
            # weighted random order without replacement; never start with the last one used
            order = list(self.rng.choice(names, size=len(names), replace=False, p=wgts / wgts.sum()))
            if len(order) > 1 and self.history and order[0] == self.history[-1][1]:
                order.append(order.pop(0))
            self.queue = order
        return str(self.queue.pop(0))

    def _start(self, tactic, trigger, pi, pj, vj):
        P = self.P
        self.state, self.tactic, self.trigger = 'tactic', tactic, trigger
        dur = getattr(P, f'{tactic}_time')
        self.state_until = self.t + dur * (1.0 + P.time_jitter * self.rng.uniform(-1, 1))
        rel = pi[:2] - pj[:2]                       # runner -> pursuer
        if self.spin == 0.0:
            # no rotation measured (loitering etc.): pick a side at random
            self.spin = float(self.rng.choice([-1.0, 1.0]))
        if tactic == 'extend':
            out = _unit(rel)
            centre = 0.5 * (self.lower + self.upper)
            to_centre = centre - pi[:2]
            # bias toward open space when within extend_distance of a wall
            room = np.min(np.r_[pi[:2] - self.lower, self.upper - pi[:2]])
            if room < P.extend_distance:
                out = _unit(out + _unit(to_centre))
            self.anchor = np.clip(pi[:2] + P.extend_distance * out, self.lower, self.upper)
        elif tactic == 'brake':
            self.anchor = pi[:2].copy()
        else:
            self.anchor = None
        self.history.append((round(self.t, 2), tactic, trigger))
        self.events.append(f't={self.t:5.1f}s  {trigger} -> {tactic}')

    def _finish(self, why):
        self.events.append(f't={self.t:5.1f}s  {self.tactic} ended ({why})')
        self.state, self.tactic, self.anchor = 'cooldown', None, None
        self.state_until = self.t + self.P.cooldown_time
        self.hist.clear()               # judge the new situation from scratch
        self._bearing_prev = None
        if why == 'reached tail':
            self.queue = []             # success: start fresh next time

    # ------------------------------------------------------------------
    def update(self, pi, pj, vj, direction, mode, distance, keepout):
        """Call once per control step (after PursuitAvoidance has picked its mode).

        Returns None for normal pursuit, or a dict with:
          target      - 2-D target point to use instead of the normal one
          gain        - tracking gain to use (still capped near the runner by the caller)
          speed_scale - extra factor (<= 1) on the speed limit
          feedforward - whether to add the runner's velocity to the command
        """
        P = self.P
        self.t += self.period
        pi, pj, vj = np.asarray(pi, float), np.asarray(pj, float), np.asarray(vj, float)
        self._observe(pi, pj, vj, mode)
        if not P.enabled:
            return None

        if self.state == 'cooldown':
            if self.t >= self.state_until:
                self.state = 'normal'
                self.last_trail_t = max(self.last_trail_t, self.t - P.stall_time + P.cooldown_time)
            return None
        if self.state == 'normal':
            trigger = self._detect(distance)
            if trigger is None:
                return None
            tactic = self._next_tactic()
            if tactic is None:
                return None
            self._start(tactic, trigger, pi, pj, vj)

        # --- a tactic is running ---
        if mode == 'trail' and self.t - self.history[-1][0] > P.min_tactic_time:
            self._finish('reached tail')
            return None
        if self.t >= self.state_until:
            self._finish('time up')
            return None

        direction = _unit(direction)
        rel = pi[:2] - pj[:2]
        speed_scale = 1.0
        gain = P.tactic_gain
        if self.tactic == 'cut':
            vj2 = vj[:2] if np.linalg.norm(vj[:2]) > P.min_speed_for_turn else direction * P.assumed_speed
            p_ahead, d_ahead = predict_on_arc(pj, vj2, self.omega, P.cut_lead_time)
            target = p_ahead - P.cut_follow_distance * d_ahead
        elif self.tactic == 'reverse':
            # Point on the runner's far side, reached by going round AGAINST the current spin.
            # Rotating the runner->pursuer vector by -spin*reverse_angle walks the target that way.
            radius = max(np.linalg.norm(rel), keepout + P.reverse_clearance)
            target = pj[:2] + _rot(_unit(rel), -self.spin * np.radians(P.reverse_angle)) * radius
        elif self.tactic == 'extend':
            target = self.anchor
        elif self.tactic == 'brake':
            target = self.anchor
            speed_scale = P.brake_speed_scale
        else:
            return None
        return {'target': np.clip(target, self.lower, self.upper), 'gain': gain,
                'speed_scale': speed_scale,
                # extend/brake are about our own position, so do not add the runner's velocity
                'feedforward': self.tactic in ('cut', 'reverse')}

    def info(self):
        return {'tactic_state': self.state, 'tactic': self.tactic or 'none',
                'tactic_trigger': self.trigger if self.state == 'tactic' else None,
                'runner_turn_rate': float(self.omega)}

    def pop_events(self):
        ev, self.events = self.events, []
        return ev
