# SPDX-License-Identifier: MPL-2.0
"""mini-fsd: browser <-> ROS 2 city sim bridge.

Browser (WebSocket) -> this app -> rosbridge (ros-sim container) -> ROS topics.
The MCU shows the driving mode on the LED matrix via the Router Bridge.
"""
import math
import time

from arduino.app_bricks.web_ui import WebUI
from arduino.app_utils import App, Bridge, Logger

from ros_link import MODE_CODES, RosLink

logger = Logger('mini-fsd')

V_FWD = 9.0            # m/s target while the forward key is held
V_REV = -3.0           # m/s target in reverse
STEER_K = math.tan(0.45) / 2.5   # yaw rate per m/s at full steering lock (wheelbase 2.5 m)

ui = WebUI()
ros = RosLink(host='ros-sim', port=9090, logger=logger)
_last_mcu_mode = [None]
_world_sent = [False]


def notify_mcu(mode):
    """Tell the sketch the mode (0 MANUAL, 1 FSD, 2 ARRIVED, 3 BLOCKED, 4 STOPPED). Never fatal."""
    code = MODE_CODES.get(mode)
    if code is None or code == _last_mcu_mode[0]:
        return
    _last_mcu_mode[0] = code
    try:
        Bridge.notify('set_mode', code)
    except Exception as e:  # sketch not ready yet, or not flashed
        logger.warning(f'MCU notify failed: {e}')


def on_drive(client, data):
    """Keys -> car commands. A car cannot turn at standstill, so steering is a fraction of speed."""
    lin = max(-1.0, min(1.0, float(data.get('lin', 0))))
    ang = max(-1.0, min(1.0, float(data.get('ang', 0))))
    v_cmd = V_FWD * lin if lin > 0 else V_REV * -lin
    w_cmd = ang * ros.speed() * STEER_K
    if lin == 0 and ang != 0:
        v_cmd = 0.0                      # steering alone does not hold speed: the car coasts to a stop
    ros.drive(v_cmd, w_cmd)


def on_goal(client, data):
    ros.set_goal(data['x'], data['y'])


def on_mode(client, data):
    ros.request_mode(str(data.get('request', '')).upper())


def on_driver(client, data):
    ros.set_driver(str(data.get('name', '')).lower())


def on_closure(client, data):
    if data.get('reopen_all'):
        ros.set_closure(reopen_all=True)
    elif data.get('id'):
        ros.set_closure(data['id'], bool(data.get('closed', True)))


def on_initial_state(client, data):
    w = ros.world_snapshot()
    if w:
        ui.send_message('world', w, client)


ui.on_message('drive', on_drive)
ui.on_message('goal', on_goal)
ui.on_message('mode', on_mode)
ui.on_message('driver', on_driver)
ui.on_message('closure', on_closure)
ui.on_message('get_initial_state', on_initial_state)
ros.on_mode_change = notify_mcu
ros.start()


def loop():
    """~10 Hz: push the latest state to every connected browser."""
    if not _world_sent[0]:
        w = ros.world_snapshot()
        if w:
            ui.send_message('world', w)
            _world_sent[0] = True
    ui.send_message('state', {**ros.state(), 'scan': ros.scan_snapshot()})
    time.sleep(0.1)


App.run(user_loop=loop)
