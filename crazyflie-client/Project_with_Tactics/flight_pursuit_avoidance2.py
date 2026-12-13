###################################
# IMPORTS

import time
import numpy as np
import json
import os
from clients_tracking import QualisysClient
# from ae483.clients import QualisysClient
from ae483.myclients import MyCrazyflieClient
from ae483.mytools import *
from tracking import travel_direction
from pursuit_avoidance import PursuitAvoidance
from match_config import CONFIG, AGGRESSION, TACTICS
from tactics import seed_from_name

# This is your latest flight.py with changes suggested by the randomized testing.
# Every change is marked "NEW:" or "CHANGED:". With the NEW parameters below set to
# their "off" values (see the notes next to each), the loop behaves like your flight.py.


###################################
# PARAMETERS

# -- PROBABLY THE SAME FOR EVERY FLIGHT IN LABS 1-10 --

# NEW: everything that differs between the two drones comes from the command line, so the SAME
# file runs on both. Example (two terminals, two radios):
#
#   python flight_pursuit_avoidance.py --uri radio://0/36/2M/E7E7E7E7E7 --me marker_deck_30 \
#       --other marker_deck_31 --deck-ids 31 32 33 34 --out drone_A.json --start-at 1733097600
#   python flight_pursuit_avoidance.py --uri radio://1/40/2M/E7E7E7E7E7 --me marker_deck_31 \
#       --other marker_deck_30 --deck-ids 41 42 43 44 --out drone_B.json --start-at 1733097600
#
# --me     : this drone's rigid body (its pose is sent to ITS drone only)
# --other  : the other drone's rigid body (only read; this is the "runner" in the code below)
# --start-at: optional Unix time at which tracking begins on both drones (see notes in the reply)
import argparse, sys
_ap = argparse.ArgumentParser()
_ap.add_argument('--uri', default='radio://0/90/2M/E7E7E7E7E7')
_ap.add_argument('--me', default='marker_deck_70')
_ap.add_argument('--other', default='marker_deck_80')
_ap.add_argument('--deck-ids', type=int, nargs=4, default=[71, 72, 73, 74])
_ap.add_argument('--out', default='TrackAndAvoidplusTactics.json')
_ap.add_argument('--start-at', type=float, default=None)
_ap.add_argument('--duration', type=float, default=60.0)
# NEW: 0 = cautious far-field chasing, 1 = most aggressive. Only affects behaviour far from the
# runner; near it the pursuer is always at least as careful as before (see AggressionProfile).
_ap.add_argument('--aggression', type=float, default=None)
# NEW: mid-flight decisions that break stalemates such as circling (see tactics.py). On by
# default. Works whether or not the OTHER drone uses them. The seed (default: from --me)
# makes two drones that both use tactics choose differently.
#   --no-tactics : no tactic maneuvers (escape stays on)
#   --no-escape  : no escape from inside the margin zone (with both flags: the old behaviour)
_ap.add_argument('--no-tactics', action='store_true')
_ap.add_argument('--no-escape', action='store_true')
_ap.add_argument('--tactics-seed', type=int, default=None)
_args = _ap.parse_args()

uri = _args.uri
pursuer = _args.me
runner = _args.other
marker_deck_ids = _args.deck_ids

# -- MAY CHANGE FROM FLIGHT TO FLIGHT --

# Specify whether or not to use the motion capture system
use_mocap = True

# Specify whether or not to use a custom controller
use_controller = True

# Specify whether or not to use a custom observer
use_observer = True

# Specify the name of the file in which to save flight data
# (CHANGE THIS FOR EVERY FLIGHT, or the previous flight's file is replaced)
data_filename = _args.out

# Specify the name of the file from which to read control gains, or None if
# this flight does not use a custom controller. This file is written by your
# design notebook.
gains_filename = 'gains.json' if use_controller else None

# Specify the variables you want to log at 100 Hz from the drone
variables = [
    # WHEN RUNNING DEFAULT CONTROLLER
    # State estimates
    'stateEstimate.x',
    'stateEstimate.y',
    'stateEstimate.z',
    'stateEstimate.yaw',
    'stateEstimate.pitch',
    'stateEstimate.roll',
    # Desired position
    'ctrltarget.x',
    'ctrltarget.y',
    'ctrltarget.z',
    # WHEN RUNNING CUSTOM CONTROLLER
    # State
    'ae483log.p_x',
    'ae483log.p_y',
    'ae483log.p_z',
    'ae483log.psi',
    'ae483log.theta',
    'ae483log.phi',
    'ae483log.v_x',
    'ae483log.v_y',
    'ae483log.v_z',
    'ae483log.w_x',
    'ae483log.w_y',
    'ae483log.w_z',
    # Desired position
    'ae483log.p_x_des',
    'ae483log.p_y_des',
    'ae483log.p_z_des',
    # Motor power commands
    'ae483log.m_1',
    'ae483log.m_2',
    'ae483log.m_3',
    'ae483log.m_4',
]

# Follow this far behind the runner's horizontal travel direction.
follow_distance = CONFIG.follow_distance

# Height at which the pursuer flies while tracking (meters)
tracking_height = CONFIG.height

# How long to track the runner (seconds).
# CHANGED: the battle-rules test is 60 s (your flight.py used CONFIG.duration = 10 s).
# Set this back to CONFIG.duration for short checks.
tracking_duration = _args.duration

# The pursuer's setpoint is always kept inside this box (meters)
box_min = CONFIG.lower
box_max = CONFIG.upper

# Largest change in the setpoint per loop (meters). At 20 Hz, 0.03 m per loop
# limits the setpoint to moving at 0.6 m/s.
max_step = CONFIG.horizontal_speed * CONFIG.period

# Minimum horizontal separation for takeoff. In pursuit, the shared VO
# controller uses its larger buffered ellipsoidal envelope.
min_separation = 0.1

# If the pursuer's own motion capture data are older than this (seconds), its
# state estimate is no longer being corrected, so stop tracking and land
pursuer_max_age = 0.3

# NEW: the same limit for the runner's data. The simulation (randomized_testing.py) treats runner
# data older than 0.2 s as lost; before, a frozen runner position would have been used as if it
# were current.
runner_max_age = 0.2

# Before takeoff, the drone's state estimate must agree with motion capture to
# within this distance (meters), or the flight is aborted
max_estimate_error = 0.1

# -- NEW: SETTINGS FROM THE RANDOMIZED TESTING --

# NEW: Runner velocity estimates smaller than this (m/s) are treated as zero before they
# reach travel_direction() and the avoidance step. In simulation, mocap noise on a STATIONARY
# runner flipped the follow direction and made the controller give up in 10 of 40 trials; a
# 0.1 m/s deadband made that 0 of 40 (0.03 and 0.05 made it worse). Costs: a runner moving
# slower than this is treated as stationary. Set to 0.0 to turn it off (your flight.py).
runner_velocity_deadband = 0.1

# NEW: When mocap data are briefly missing (a dropout), hold the current setpoint instead of
# landing at once. Land if data are still missing after this many seconds. (The pursuer's data
# are also limited by pursuer_max_age above, which is the shorter limit for the pursuer.)
# Set to 0.0 to land at the first missing sample (your flight.py).
mocap_hold_time = 0.4

# NEW: When the avoidance step finds no feasible command ("stop"), hold position and retry for
# this many seconds, then land. In simulation the pursuer gave up in about 37% of random trials
# (mostly when the drone's real response lag was larger than assumed); a stop is often only
# momentary. Set to 0.0 to land at the first stop (your flight.py).
avoidance_hold_time = 1.0

# NEW: Tracking starts only when the measured height is within this of tracking_height (meters).
height_tolerance = 0.1

# NEW: Land if the measured position leaves the flight box by more than this (meters).
geofence_margin = 0.3

# NEW: Time the pursuer needs inside the target region (battle rules: 40 s of 60 s). Only used
# for the score printed at the end.
score_pass_seconds = 40.0

###################################
# NEW: SCORING HELPER (same rule as the simulation: behind the runner, scoring_min to scoring_max,
# within scoring_angle_degrees of the runner's direction of travel, from the runner's smoothed
# position track). It is only used to print a score and does not affect the flight.

def score_time_in_region(t, p_pursuer, p_runner, smooth_s=0.3, min_speed=0.05):
    t = np.asarray(t, float)
    P = np.asarray(p_pursuer, float)
    R = np.asarray(p_runner, float)
    if len(t) < 5:
        return 0.0, 0.0
    dt = float(np.median(np.diff(t)))
    v = np.gradient(R, dt, axis=0)
    k = max(1, int(round(smooth_s / dt)))
    if k > 1:
        kernel = np.ones(k) / k
        v = np.column_stack([np.convolve(v[:, i], kernel, mode='same') for i in range(2)])
    speed = np.linalg.norm(v, axis=1)
    heading = np.zeros_like(v)
    last = None
    for i in range(len(v)):
        if speed[i] >= min_speed:
            last = v[i] / speed[i]
        if last is not None:
            heading[i] = last
    rel = P - R
    d = np.linalg.norm(rel, axis=1)
    cosang = np.sum(rel * -heading, axis=1) / np.maximum(d, 1e-12)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    inside = ((d >= CONFIG.scoring_min) & (d <= CONFIG.scoring_max)
              & (ang <= CONFIG.scoring_angle_degrees) & np.any(heading != 0, axis=1))
    return float(inside.sum() * dt), float(len(t) * dt)

###################################
# FLIGHT CODE

# Read control gains, if this flight uses a custom controller. The date is
# printed so that you notice if you are about to fly with gains from an
# earlier design that you forgot to export.
gains = None
gains_created = None
if gains_filename is not None:
    with open(gains_filename, 'r') as f:
        gains_file = json.load(f)
    gains = gains_file['gains']
    gains_created = gains_file['created']
    print(f'Using {len(gains)} gains from {gains_filename}, written {gains_created}')

# Create and start the client that will connect to the drone
drone_client = MyCrazyflieClient(
    uri,
    use_controller=use_controller,
    use_observer=use_observer,
    marker_deck_ids=marker_deck_ids if use_mocap else None,
    variables=variables,
)

# Create this now so that it always exists, even if we never get far enough to
# connect to the motion capture system
mocap_client = None

# NEW: per-step log of the pursuit loop, saved with the flight data
pursuit_log = {'t': [], 'status': [], 'q': [], 'command': [], 'pursuer': [], 'runner': [],
               'target': [], 'reason': []}
end_reason = 'did not start tracking'
avoidance = None   # NEW: created after takeoff; checked when saving the tactic history

# Everything from here until "finally" is what happens during your flight. If
# anything goes wrong - including if you press Ctrl-C - the code in the
# "finally" block still runs, stopping the motors, disarming the drone, and
# disconnecting.
try:
    # Wait until the client is fully connected to the drone and until the state
    # estimate has had time to converge
    drone_client.wait_until_ready()

    # Send the control gains to the drone and confirm they arrived. This does
    # nothing if gains is None. It happens before the motion capture system is
    # started so that as little time as possible passes between the start of
    # motion capture data and the start of flight - the smaller that gap, the
    # easier it is to align the two sets of data afterward.
    drone_client.set_gains(gains)

    # Create and start the client that will connect to the motion capture system.
    # Only the pursuer's pose goes to the drone; the runner is only read.
    if use_mocap:
        mocap_client = QualisysClient([{'name': pursuer, 'callback': drone_client.send_pose},
                                       {'name': runner, 'callback': None}])

    # Arm the drone. Brushless drones will not spin their motors until they are
    # armed. Brushed drones do not need to be armed, but arming them does no
    # harm, so the same flight code works for both.
    drone_client.arm()

    drone_client.stop(1.0)

    # Make sure both drones are visible to the motion capture system before
    # flying. This raises an exception (and so never takes off) if either
    # rigid body is missing.
    mocap_client.wait_for_data(pursuer)
    mocap_client.wait_for_data(runner)

    posi_p, _, _ = mocap_client.get_latest(pursuer, max_age=pursuer_max_age)
    if posi_p is None:
        raise RuntimeError('No MoCap data found for pursuer')
    position = np.array(posi_p[:3], dtype=float)
    if np.any(position[:2] < box_min[:2]) or np.any(position[:2] > box_max[:2]):
        print(position)
        raise RuntimeError('Initial position is outside the flight box')
    if not box_min[2] <= tracking_height <= box_max[2]:
        raise ValueError('Tracking height is outside the match')
    posi_r, runner_velocity, _ = mocap_client.get_latest(runner, max_age=runner_max_age)
    if posi_r is None or np.linalg.norm(position[:2] - posi_r[:2]) < min_separation:
        raise RuntimeError('Runner is missing or too close for takeoff')

    # Until the runner moves, use the direction from pursuer to runner.
    runner_direction = np.array(posi_r[:2]) - position[:2]
    runner_direction /= np.linalg.norm(runner_direction)
    command = position.copy()
    landing_z = position[2]  # Return to the measured starting surface height.
    period = CONFIG.period

    # Helper to move pursuer drone
    def send(position):
        drone_client.cf.commander.send_position_setpoint(*position, 0.0)

    # CHANGED: `check` lets the landing continue even if mocap is lost or the runner is close.
    # Before, an exception during the landing skipped the smooth descent and the drone dropped
    # when the connection was closed. Takeoff keeps the checks.
    def change_altitude(goal, check=True):
        start = command[2]
        distance = abs(goal - start)
        if distance < 1e-9:
            return
        duration = max(1.875 * distance / CONFIG.vertical_speed,
                       np.sqrt(5.774 * distance / CONFIG.vertical_acceleration), period)
        steps = int(np.ceil(duration / period))
        for k in range(1, steps + 1):
            if check:
                pp, _, _ = mocap_client.get_latest(pursuer, max_age=pursuer_max_age)
                pr, _, _ = mocap_client.get_latest(runner, max_age=runner_max_age)
                if pp is None or pr is None:
                    raise RuntimeError('Lost mocap during altitude transition')
                if np.linalg.norm(np.array(pp[:2])-pr[:2]) < min_separation:
                    raise RuntimeError('Minimum separation during altitude transition')
            u = k / steps
            command[2] = start + (goal-start)*(10*u**3-15*u**4+6*u**5)
            send(command)
            time.sleep(period)

    # Lower smoothly to the measured starting surface.
    def descend():
        change_altitude(landing_z, check=False)
        drone_client.stop(1.0)

    try:
        change_altitude(tracking_height)

        # NEW: do not start tracking until the drone has actually reached the tracking height.
        # (Hold the setpoint and wait up to 4 s; otherwise land and say what the measured height was.)
        settle_start = time.time()
        while True:
            pp, _, _ = mocap_client.get_latest(pursuer, max_age=pursuer_max_age)
            if pp is not None and abs(pp[2] - tracking_height) <= height_tolerance:
                print(f'At tracking height (mocap z = {pp[2]:.2f} m, commanded {tracking_height:.2f} m)')
                break
            if time.time() - settle_start > 4.0:
                raise RuntimeError(
                    f'Drone did not reach the tracking height: mocap z = '
                    f'{"missing" if pp is None else f"{pp[2]:.2f} m"}, commanded {tracking_height:.2f} m. '
                    f'Check that the drone really lifted off, and that mocap z is zero at the floor.')
            send(command)
            time.sleep(period)

        tactics_seed = (seed_from_name(pursuer) if _args.tactics_seed is None else _args.tactics_seed)
        avoidance = PursuitAvoidance(command, box_min, box_max, tracking_height,
                                     period, max_step, follow_distance, level=_args.aggression,
                                     tactics_seed=tactics_seed, use_tactics=not _args.no_tactics,
                                     use_escape=not _args.no_escape)
        print(f'Aggression level {avoidance.level:.2f}')
        print(f'Tactics {"ON" if avoidance.tactics.P.enabled else "OFF"} (seed {tactics_seed}), '
              f'escape {"ON" if avoidance.tactics.P.escape_enabled else "OFF"}')
        if _args.start_at is not None:   # NEW: both drones hover here until the agreed start time
            while time.time() < _args.start_at:
                send(command)
                time.sleep(period)
        start_time = time.time()
        end_reason = f'completed {tracking_duration:.0f} s'
        missing_since = None      # NEW: when mocap data first went missing
        stopped_since = None      # NEW: when the avoidance step first returned 'stop'
        next_tick = time.time()
        while time.time() - start_time < tracking_duration:
            now = time.time() - start_time
            posi_p, pursuer_velocity, _ = mocap_client.get_latest(pursuer, max_age=pursuer_max_age)
            posi_r, runner_velocity, _ = mocap_client.get_latest(runner, max_age=runner_max_age)

            # NEW: hold through short dropouts instead of landing at the first missing sample
            if posi_p is None or posi_r is None:
                missing_since = now if missing_since is None else missing_since
                if now - missing_since >= mocap_hold_time:
                    print('Lost motion capture')
                    end_reason = 'lost motion capture'
                    break
                send(command)
                next_tick += period
                time.sleep(max(0.0, next_tick - time.time()))
                continue
            missing_since = None

            # NEW: geofence on the measured position
            if (np.any(np.array(posi_p[:2]) < box_min[:2] - geofence_margin)
                    or np.any(np.array(posi_p[:2]) > box_max[:2] + geofence_margin)):
                print('Pursuer left the flight box - landing')
                end_reason = 'left flight box'
                break

            # NEW: treat a tiny runner velocity estimate as zero (see runner_velocity_deadband)
            if runner_velocity is not None and np.linalg.norm(runner_velocity[:2]) < runner_velocity_deadband:
                runner_velocity = np.zeros(len(runner_velocity))
            runner_direction = travel_direction(runner_velocity, runner_direction)
            # CHANGED: the avoidance step is given horizontal (x, y) values only; it then places both
            # drones at tracking_height. Your pursuit_avoidance.py limits how far the measured
            # position may lag the plan (max_lead = 0.35 m) in 3-D, so a drone still climbing or a
            # z offset in mocap stopped the controller at once (e.g. measured z = 0.10 m with
            # tracking_height 0.5 m). Height is already controlled by the altitude ramps.
            next_command, target, status = avoidance.step(
                np.array(posi_p[:2]), np.array(pursuer_velocity[:2]),
                np.array(posi_r[:2]), np.array(runner_velocity[:2]), runner_direction,
                runner_attitude=posi_r[3:7], own_attitude=posi_p[3:7])   # NEW: mocap quaternions
            for event in avoidance.tactics.pop_events():    # NEW: print each tactic decision
                print(f'  tactic: {event}')

            q = float('nan')        # horizontal q: both drones placed at the same height (worst case)
            q3 = float('nan')       # TRUE q: uses the measured heights, this is the one that says whether envelopes overlapped
            try:
                from pursuit_avoidance import normalized_separation
                q = float(normalized_separation(
                    np.array([posi_p[0], posi_p[1], tracking_height]),
                    np.array([posi_r[0], posi_r[1], tracking_height]), avoidance.params))
                q3 = float(normalized_separation(np.array(posi_p[:3]), np.array(posi_r[:3]), avoidance.params))
            except Exception:
                pass
            pursuit_log['t'].append(now)
            pursuit_log['status'].append(status)
            pursuit_log['q'].append(q)
            pursuit_log.setdefault('q_true3d', []).append(q3)
            pursuit_log['command'].append([float(x) for x in next_command[:2]])
            pursuit_log['pursuer'].append([float(x) for x in posi_p[:2]])
            pursuit_log.setdefault('pursuer_z', []).append(float(posi_p[2]))
            pursuit_log['runner'].append([float(x) for x in posi_r[:2]])
            pursuit_log['target'].append([float(x) for x in target[:2]])
            pursuit_log['reason'].append(avoidance.last_reason)
            pursuit_log.setdefault('schedule', []).append(dict(avoidance.last_info))   # NEW

            if status == 'stop':
                # CHANGED: hold and retry for avoidance_hold_time instead of landing right away
                stopped_since = now if stopped_since is None else stopped_since
                if now - stopped_since >= avoidance_hold_time:
                    lead = float(np.linalg.norm(np.array(avoidance.sp[:2]) - np.array(posi_p[:2])))
                    print(f'Avoidance stop: {avoidance.last_reason} - landing')
                    print(f'  state at the stop: pursuer ({posi_p[0]:+.2f}, {posi_p[1]:+.2f}, z={posi_p[2]:.2f})  '
                          f'runner ({posi_r[0]:+.2f}, {posi_r[1]:+.2f}, z={posi_r[2]:.2f})  '
                          f'distance {np.linalg.norm(np.array(posi_p[:2]) - np.array(posi_r[:2])):.2f} m')
                    print(f'  pursuer speed {np.linalg.norm(pursuer_velocity[:2]):.2f} m/s, runner speed '
                          f'{np.linalg.norm(runner_velocity[:2]):.2f} m/s, plan-to-measured lead {lead:.2f} m '
                          f'(limit {CONFIG.max_lead:.2f}), planned velocity {np.linalg.norm(avoidance.v_cmd[:2]):.2f} m/s')
                    end_reason = f'avoidance stop: {avoidance.last_reason}'
                    break
                avoidance.v_cmd[:] = 0.0      # we are holding still, so plan from zero velocity
                send(command)
                next_tick += period
                time.sleep(max(0.0, next_tick - time.time()))
                continue
            stopped_since = None

            command[:] = next_command
            send(command)
            # CHANGED: sleep to a fixed schedule so the loop runs at 1 / period Hz regardless of
            # how long the computation took (the simulation assumes exactly that rate)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.time()))
    finally:
        descend()


except KeyboardInterrupt:
    end_reason = 'interrupted (Ctrl-C)'
    print('\nInterrupted - stopping the motors and saving whatever data were collected.')

finally:
    # Stop the motors, disarm, and disconnect from the drone. Each step is
    # guarded so that a failure in one of them cannot prevent the others - and,
    # in particular, cannot prevent your flight data from being saved.
    try:
        drone_client.close()
    except Exception as e:
        print(f'Error while closing the connection to the drone: {e}')

    # Disconnect from the motion capture system
    if mocap_client is not None:
        try:
            mocap_client.close()
        except Exception as e:
            print(f'Error while closing the connection to the motion capture system: {e}')

    # Assemble flight data from both clients. The gains are saved along with the
    # data, so that every flight says for itself which controller flew it.
    data = {}
    data['gains'] = drone_client.gains
    data['gains_created'] = gains_created if drone_client.gains is not None else None
    data['use_controller'] = use_controller
    data['drone'] = drone_client.data
    data['mocap'] = mocap_client.data.get(pursuer, {}) if use_mocap and mocap_client is not None else {}
    data['bodies'] = mocap_client.data if use_mocap and mocap_client is not None else {}

    # NEW: the pursuit log, the settings used, and a printed score
    data['pursuit'] = pursuit_log
    data['pursuit_settings'] = {
        'pursuer': pursuer, 'runner': runner, 'end_reason': end_reason,
        'tracking_duration': tracking_duration, 'follow_distance': follow_distance,
        'runner_velocity_deadband': runner_velocity_deadband, 'mocap_hold_time': mocap_hold_time,
        'avoidance_hold_time': avoidance_hold_time, 'geofence_margin': geofence_margin,
        'aggression_level': (AGGRESSION.level if _args.aggression is None else _args.aggression),
        'aggression_profile': {k: v for k, v in vars(AGGRESSION).items() if not k.startswith('_')},
        'use_tactics': not _args.no_tactics,
        'use_escape': not _args.no_escape,
        'tactics_seed': (seed_from_name(pursuer) if _args.tactics_seed is None else _args.tactics_seed),
        'tactics_profile': {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(TACTICS).items()
                            if not k.startswith('_')},
        'config': {k: (v if isinstance(v, (int, float)) else str(v)) for k, v in vars(CONFIG).items()
                   if not k.startswith('_')},
    }
    if avoidance is not None:    # NEW: every tactic decision as (time, tactic, trigger)
        data['pursuit_settings']['tactics_history'] = [list(h) for h in avoidance.tactics.history]
        statuses = pursuit_log['status']
        print(f'Tactics used: {len(avoidance.tactics.history)}  '
              f'({", ".join(f"{h[1]}@{h[0]:.0f}s" for h in avoidance.tactics.history) or "none"}); '
              f'escape steps: {statuses.count("escaping")}')
    try:
        if len(pursuit_log['t']) > 5:
            t_in, t_total = score_time_in_region(pursuit_log['t'], pursuit_log['pursuer'], pursuit_log['runner'])
            q_arr = np.array(pursuit_log['q'], float)
            q_min = float(np.nanmin(q_arr)) if np.any(np.isfinite(q_arr)) else float('nan')
            q3_arr = np.array(pursuit_log.get('q_true3d', []), float)
            q3_min = float(np.nanmin(q3_arr)) if np.any(np.isfinite(q3_arr)) else float('nan')
            data['pursuit_settings'].update(time_in_region=t_in, tracked_seconds=t_total, q_min_20hz=q_min,
                                            q_min_true3d_20hz=q3_min)
            print(f'Ended: {end_reason}')
            print(f'Time in target region (from the 20 Hz loop log): {t_in:.1f} s of {t_total:.1f} s tracked '
                  f'(a 60 s test needs {score_pass_seconds:.0f} s). Lowest q at 20 Hz: {q_min:.2f} horizontal-only, '
                  f'{q3_min:.2f} TRUE 3-D (envelopes overlapped only if the 3-D value is < 1).')
            print('For the official number, score the 100 Hz mocap log in data["bodies"].')
        else:
            print(f'Ended: {end_reason} (no pursuit data to score)')
    except Exception as e:
        print(f'Could not compute the score: {e}')

    # Write flight data to a file. We write to a temporary file first and then
    # rename it, which is an operation the operating system does all at once.
    # That way, if anything interrupts the writing, you are left with your
    # previous data file rather than with a half-written one that cannot be
    # read at all.
    temporary_filename = data_filename + '.partial'
    with open(temporary_filename, 'w') as outfile:
        json.dump(data, outfile, sort_keys=False)
    os.replace(temporary_filename, data_filename)
    print(f'Wrote flight data to {data_filename}')


# uv run ae483-reboot "radio://0/36/2M/E7E7E7E7E7"

# uv run ae483-flash "radio://0/36/2M/E7E7E7E7E7" --brushless