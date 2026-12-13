###################################
# IMPORTS

import time
import numpy as np
import json
import os
from clients_tracking import QualisysClient
# from ae483.clients import QualisysClient
from ae483.myclients import MyCrazyflieClient


###################################
# PARAMETERS

# -- PROBABLY THE SAME FOR EVERY FLIGHT IN LABS 1-10 --

# Specify the uri of the drone to which you want to connect (if your radio
# channel is X, the uri should be 'radio://0/X/2M/E7E7E7E7E7')
uri = 'radio://0/36/2M/E7E7E7E7E7'

# Specify the name of the rigid body that corresponds to your active marker
# deck in the motion capture system. If your marker deck number is X, this name
# should be 'marker_deck_X'.
pursuer = 'marker_deck_30'
runner = 'marker_deck_16'

# Specify the marker IDs that correspond to your active marker deck in the
# motion capture system. If your marker deck number is X, these IDs should be
# [X + 1, X + 2, X + 3, X + 4]. They are listed in clockwise order (viewed
# top-down), starting from the front.
marker_deck_ids = [31, 32, 33, 34]

# -- MAY CHANGE FROM FLIGHT TO FLIGHT --

# Specify whether or not to use the motion capture system
use_mocap = True

# Specify whether or not to use a custom controller
use_controller = False

# Specify whether or not to use a custom observer
use_observer = False

# Specify the name of the file in which to save flight data
data_filename = 'mocap_test.json'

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

latest_runner_position = None

def update_runner_target(pose):
    global latest_runner_position
    x, y, z, qx, qy, qz, qw = pose
    latest_runner_position = (x,y,z)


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

    # Create and start the client that will connect to the motion capture system
    if use_mocap:
        mocap_client = QualisysClient([{'name': pursuer, 'callback': drone_client.send_pose},
                                       {'name': runner, 'callback' : None}])

    # Arm the drone. Brushless drones will not spin their motors until they are
    # armed. Brushed drones do not need to be armed, but arming them does no
    # harm, so the same flight code works for both.

    # from threading import Thread
    # Thread(target=mocap_client.monitor,
    #     kwargs={'names': [runner], 'duration': 5., 'rate_hz': 5.},
    #     daemon=True).start()

    # drone_client.arm()
    # pose, vel, age = mocap_client.get_latest(pursuer)
    # if pose is not None:
    #     rx, ry, rz = pose[:3]




    # pose, vel, age = mocap_client.get_latest(runner)
    # if pose is not None:
    #     rx, ry, rz = pose[:3]

    # drone_client.stop(5.0)


    # # Graceful takeoff
    # drone_client.move(0.0, 0.0, 0.20, 0.0, 1.0)
    # drone_client.move(0.0, 0.0, 0.35, 0.0, 1.0)
    # drone_client.move(0.0, 0.0, 0.50, 0.0, 1.0)

    # # Hover for ten seconds
    # drone_client.move(0.0, 0.0, 0.50, 0.0, 10.0)

    # # Graceful landing
    # drone_client.move(0.0, 0.0, 0.50, 0.0, 1.0)
    # drone_client.move(0.0, 0.0, 0.35, 0.0, 1.0)
    # drone_client.move(0.0, 0.0, 0.20, 0.0, 1.0)


    mocap_client.wait_for_data(pursuer)
    mocap_client.wait_for_data(runner)

    # ... arm, takeoff ...

    target = np.array([0.0, 0.0, 0.5])
    start = time.time()
    while time.time() - start < 10.0:
        pose, vel, age = mocap_client.get_latest(runner)
        if pose is not None:                       # fresh data; otherwise hold last target
            rx, ry, _ = pose[:3]
            target[0] = np.clip(rx - 0.5, -1.0, 1.0)   # stay 0.5 m behind in x, inside a safe box
            target[1] = np.clip(ry,       -1.0, 1.0)
            # target[2] stays fixed - don't follow the runner's height
        drone_client.cf.commander.send_position_setpoint(*target, 0.0)
        time.sleep(0.1)


except KeyboardInterrupt:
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