# SPDX-License-Identifier: MPL-2.0
"""Thin roslibpy wrapper: talks to the ros-sim container's rosbridge websocket.

Keeps the latest state in plain attributes. The roslibpy callbacks run on its own thread, so main.py only
*reads* these (through snapshot helpers) and pushes them to the browser from its own loop.
"""
import json
import math
import threading

import roslibpy

MODE_CODES = {'MANUAL': 0, 'FSD': 1, 'ARRIVED': 2, 'BLOCKED': 3, 'STOPPED': 4}


class RosLink:
    def __init__(self, host='ros-sim', port=9090, logger=None):
        self.log = logger
        self.ros = roslibpy.Ros(host=host, port=port)
        self.lock = threading.Lock()
        self.pose = None            # {x, y, yaw, v, w}
        self.scan = None            # {min, inc, max, ranges}
        self.mode, self.reason, self.has_goal = 'MANUAL', '', False
        self.world = None           # city description (dict), sent to the browser once
        self.path = []              # [[x, y], ...] planned route
        self.dyn = {'signals': {}, 'peds': []}
        self.behavior = {'status': '', 'text': '', 'info': {}}
        self.rules = {'counts': {}, 'events': []}
        self.closures = {'closed': [], 'note': '', 'seq': 0}
        self.on_mode_change = None  # callback(mode_str)
        self._pubs, self._subs = {}, []

    # ---- lifecycle -----------------------------------------------------
    def start(self):
        self.ros.on_ready(self._on_ready)
        self.ros.run()  # non-blocking: starts the twisted reactor in a background thread

    def connected(self):
        return self.ros.is_connected

    def _info(self, msg):
        if self.log:
            self.log.info(msg)

    def _on_ready(self):
        self._info('connected to rosbridge')
        self._pubs = {
            'teleop': roslibpy.Topic(self.ros, '/teleop/cmd_vel', 'geometry_msgs/msg/Twist'),
            'goal': roslibpy.Topic(self.ros, '/fsd/goal', 'geometry_msgs/msg/PoseStamped'),
            'request': roslibpy.Topic(self.ros, '/mode_request', 'std_msgs/msg/String'),
            'driver': roslibpy.Topic(self.ros, '/fsd/driver', 'std_msgs/msg/String'),
            'closure': roslibpy.Topic(self.ros, '/closures/set', 'std_msgs/msg/String'),
        }
        subs = [
            ('/odom', 'nav_msgs/msg/Odometry', self._on_odom, 100),
            ('/scan', 'sensor_msgs/msg/LaserScan', self._on_scan, 100),
            ('/mode', 'std_msgs/msg/String', self._on_mode, 0),
            ('/fsd/path', 'nav_msgs/msg/Path', self._on_path, 0),
            ('/fsd/behavior', 'std_msgs/msg/String', self._json_into('behavior'), 100),
            ('/sim/dynamic', 'std_msgs/msg/String', self._json_into('dyn'), 100),
            ('/rules', 'std_msgs/msg/String', self._json_into('rules'), 0),
            ('/closures', 'std_msgs/msg/String', self._json_into('closures'), 0),
            ('/world', 'std_msgs/msg/String', self._json_into('world'), 0),
        ]
        for name, typ, cb, throttle in subs:
            t = roslibpy.Topic(self.ros, name, typ, throttle_rate=throttle, queue_length=1)
            t.subscribe(cb)
            self._subs.append(t)

    # ---- outgoing ------------------------------------------------------
    def drive(self, v_cmd, w_cmd):
        if 'teleop' not in self._pubs:
            return
        self._pubs['teleop'].publish(roslibpy.Message(
            {'linear': {'x': float(v_cmd), 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': float(w_cmd)}}))

    def set_goal(self, x, y):
        if 'goal' not in self._pubs:
            return
        self._pubs['goal'].publish(roslibpy.Message({
            'header': {'frame_id': 'map'},
            'pose': {'position': {'x': float(x), 'y': float(y), 'z': 0.0},
                     'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}}}))

    def set_driver(self, name):
        if name in ('rules', 'learned') and 'driver' in self._pubs:
            self._pubs['driver'].publish(roslibpy.Message({'data': name}))

    def set_closure(self, lid=None, closed=True, reopen_all=False):
        if 'closure' in self._pubs:
            req = {'reopen_all': True} if reopen_all else {'id': str(lid), 'closed': bool(closed)}
            self._pubs['closure'].publish(roslibpy.Message({'data': json.dumps(req)}))

    def request_mode(self, mode):
        if mode in ('FSD', 'MANUAL', 'STOP') and 'request' in self._pubs:
            self._pubs['request'].publish(roslibpy.Message({'data': mode}))

    # ---- incoming ------------------------------------------------------
    def _json_into(self, attr):
        def cb(m):
            try:
                value = json.loads(m['data'])
            except (ValueError, KeyError):
                return
            with self.lock:
                setattr(self, attr, value)
        return cb

    def _on_odom(self, m):
        q = m['pose']['pose']['orientation']
        p = m['pose']['pose']['position']
        with self.lock:
            self.pose = {'x': p['x'], 'y': p['y'], 'yaw': math.atan2(2.0 * q['w'] * q['z'], 1.0 - 2.0 * q['z'] * q['z']),
                         'v': m['twist']['twist']['linear']['x'], 'w': m['twist']['twist']['angular']['z']}

    def _on_scan(self, m):
        with self.lock:
            self.scan = {'min': m['angle_min'], 'inc': m['angle_increment'], 'max': m['range_max'],
                         'ranges': [round(r, 1) if r is not None else m['range_max'] for r in m['ranges']]}

    def _on_mode(self, m):
        parts = m['data'].split('|')
        mode = parts[0]
        reason = parts[1] if len(parts) > 1 else ''
        has_goal = len(parts) > 2 and parts[2] == '1'
        changed = mode != self.mode
        with self.lock:
            self.mode, self.reason, self.has_goal = mode, reason, has_goal
        if changed and self.on_mode_change:
            self.on_mode_change(mode)

    def _on_path(self, m):
        with self.lock:
            self.path = [[round(p['pose']['position']['x'], 1), round(p['pose']['position']['y'], 1)] for p in m['poses']]

    # ---- snapshots for the UI -----------------------------------------
    def speed(self):
        return self.pose['v'] if self.pose else 0.0

    def state(self):
        with self.lock:
            return {'connected': self.connected(), 'pose': self.pose, 'mode': self.mode, 'reason': self.reason,
                    'has_goal': self.has_goal, 'path': self.path, 'signals': self.dyn.get('signals', {}),
                    'peds': self.dyn.get('peds', []), 'behavior': self.behavior, 'rules': self.rules,
                    'closures': self.closures}

    def scan_snapshot(self):
        with self.lock:
            return self.scan

    def world_snapshot(self):
        with self.lock:
            return self.world
