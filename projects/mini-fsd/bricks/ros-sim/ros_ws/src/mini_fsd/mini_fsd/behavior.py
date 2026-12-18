"""The 'driver': route -> speed plan -> steering, with traffic behaviours. Pure python/numpy, no ROS.

Static knowledge (lane graph, where stop lines and crosswalks are) comes from the World ("HD map").
Dynamic knowledge (signal colours, pedestrians) only arrives through `perception` dicts, and lidar `obstacles`.
"""
import math

import numpy as np

from mini_fsd.vehicle import HALF_LEN as FRONT
from mini_fsd.world import HALF, World

A_C = 2.0            # planned (comfortable) deceleration, m/s^2
A_YELLOW = 3.0       # braking we accept for a yellow light
A_LAT = 2.0          # lateral acceleration limit used for curve speeds
V_CRUISE = 9.0
STOP_BUFFER = 0.4    # bumper stops this far before a line
CW_BUFFER = 1.3      # ...and this far before a crosswalk with a pedestrian (they wander ~0.7 m past its edge)
DWELL_S = 2.0
CAUTION_V = 3.0     # slow approach to a crosswalk with someone nearby
SIGNAL_MEMORY_S = 1.0
PED_MEMORY_S = 1.5   # keep (and extrapolate) pedestrians that just dropped out of view
HAZARD_W, HAZARD_U = 2.0, 6.2                 # on the crosswalk or waiting at the kerb (kerb is at 5.0 m): yield
CAUTION_W, CAUTION_U = 3.2, 8.5               # nearby: slow down on approach


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def stop_speed(d):
    """Speed that lets the car stop in `d` metres at A_C, with a small creep so it actually arrives."""
    if d <= 0.12:
        return 0.0
    v = math.sqrt(2.0 * A_C * d)
    return max(v, 0.4) if d > 0.4 else v


class Route:
    def __init__(self, world, pts, eids):
        self.pts = pts
        self.eids = eids
        n = len(pts)
        ds = np.hypot(*np.diff(pts, axis=0).T) if n > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        d = np.diff(pts, axis=0)
        yaw = np.arctan2(d[:, 1], d[:, 0])
        self.yaw = np.concatenate([yaw, yaw[-1:]])
        dyaw = np.concatenate([[0.0], np.unwrap(self.yaw)[1:] - np.unwrap(self.yaw)[:-1]])
        k = np.abs(dyaw) / np.maximum(np.concatenate([[1.0], ds]), 1e-3)
        w = 3
        self.curv = np.convolve(np.pad(k, w, mode='edge'), np.ones(2 * w + 1) / (2 * w + 1), mode='valid')
        self.limit = np.array([world.edges[e].limit for e in eids])
        cap = np.minimum(np.minimum(self.limit, np.sqrt(A_LAT / np.maximum(self.curv, 1e-3))), V_CRUISE)
        vp = cap.copy()
        for i in range(n - 2, -1, -1):                     # brake early for slower sections
            vp[i] = min(vp[i], math.sqrt(vp[i + 1] ** 2 + 2 * A_C * (self.s[i + 1] - self.s[i])))
        self.vp = vp
        self.length = float(self.s[-1])
        self.features = self._features(world)

    def _features(self, world):
        # look 6 m past the end too: the car's nose reaches that far when it stops at the goal
        ext = 12
        step = np.array([math.cos(self.yaw[-1]), math.sin(self.yaw[-1])]) * 0.5
        pts = np.vstack([self.pts, self.pts[-1] + step * np.arange(1, ext + 1)[:, None]])
        s_all = np.concatenate([self.s, self.s[-1] + 0.5 * np.arange(1, ext + 1)])
        yaw_all = np.concatenate([self.yaw, np.full(ext, self.yaw[-1])])
        feats = []
        for sl in world.stop_lines:
            dist = np.hypot(pts[:, 0] - sl['x'], pts[:, 1] - sl['y'])
            ok = (dist < 0.6) & (np.cos(yaw_all - sl['yaw']) > 0.9)
            if ok.any():
                k = int(np.argmin(np.where(ok, dist, 1e9)))
                feats.append({'type': sl['kind'], 'id': sl['id'], 's': float(s_all[k]), 'released': False,
                              'dwell': 0.0, 'decision': None, 'passed': False})
        for cw in world.crosswalks:
            rel = pts - np.array([cw['cx'], cw['cy']])
            w = rel[:, 0] * cw['wx'] + rel[:, 1] * cw['wy']
            u = rel[:, 0] * cw['ax'] + rel[:, 1] * cw['ay']
            inside = (np.abs(w) <= cw['half_w'] + 0.1) & (np.abs(u) <= HALF)
            idx = np.flatnonzero(inside)
            if idx.size:
                runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                for n, r in enumerate(runs):
                    feats.append({'type': 'crosswalk', 'id': f"{cw['id']}#{n}", 'cw': cw,
                                  'sa': float(s_all[r[0]]), 'sb': float(s_all[r[-1]]), 'passed': False})
        feats.sort(key=lambda f: f.get('s', f.get('sa')))
        return feats


class Driver:
    def __init__(self, world: World):
        self.world = world
        self.route = None
        self.k = 0
        self.goal = None
        self.closed = frozenset()      # ids of closed street links
        self.seen = {}                  # signal id -> (state, time last seen)
        self.ped_mem = {}               # pedestrian id -> (last report, time last seen)
        self.blocked_t = 0.0

    # ---- planning -----------------------------------------------------------
    def plan(self, x, y, yaw, goal):
        """Returns (ok, message). On success `self.route` is ready."""
        self.route = None
        self.goal = goal
        skip = self.world.closed_edges(self.closed)
        e0, k0, d0 = self.world.locate(x, y, yaw, skip)
        if d0 > 4.0:
            return False, 'not on a road: drive back onto a lane first'
        res, why = self._route_to_goal((e0, k0), goal, skip)
        if res is None:
            return False, why
        self.route = Route(self.world, *res)
        self.k, self.blocked_t, self.seen, self.ped_mem = 0, 0.0, {}, {}
        return True, f'route {self.route.length:.0f} m'

    def _route_to_goal(self, start, goal, skip):
        """(route result, '') or (None, why)."""
        e1, k1, d1 = self.world.locate(goal[0], goal[1])
        if d1 > 14.0:
            return None, 'goal is not near a road'
        if self.world.edge_link(e1) in self.closed:
            return None, 'the destination is on a closed road'
        if e1 in skip:                                   # a turn into a closed street: use the nearest open lane
            e1, k1, d1 = self.world.locate(goal[0], goal[1], skip=skip)
        res = self.world.route(start, (e1, k1), skip)
        if res is None or len(res[0]) < 3:
            why = 'no way there with these roads closed (the car cannot U-turn)' if self.closed else 'no route to the goal'
            return None, why
        return res, ''

    # ---- road closures --------------------------------------------------------
    def set_closed(self, closed):
        self.closed = frozenset(closed)

    def reroute(self, x, y, yaw):
        """Call after `set_closed` during a trip. Returns ('unchanged' | 'rerouted' | 'blocked', message).

        The route is only replaced when it now runs into a closed street, or when a reopened street makes it clearly shorter.
        What the car has already done at stop signs and lights is carried over.
        """
        old = self.route
        if old is None:
            return 'unchanged', ''
        k = self._progress(x, y)[0]
        skip = self.world.closed_edges(self.closed)
        cur = int(old.eids[k])                           # the lane or turn the car is on now
        blocked_ahead = bool(skip.intersection(int(e) for e in old.eids[k:] if e != cur))
        pts = self.world.edges[cur].pts
        start = (cur, int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y))))
        res, why = self._route_to_goal(start, self.goal, skip)
        if res is None:
            if not blocked_ahead:
                return 'unchanged', ''
            self.route = None
            return 'blocked', why
        new = Route(self.world, *res)
        remaining = old.length - float(old.s[k])
        if not blocked_ahead and new.length > remaining - 10.0:
            return 'unchanged', ''
        done = {f['id']: f for f in old.features if f['type'] != 'crosswalk'}
        for f in new.features:
            prev = done.get(f['id'])
            if prev:
                for key in ('released', 'dwell', 'decision'):
                    f[key] = prev[key]
        self.route, self.k, self.blocked_t = new, 0, 0.0
        return 'rerouted', f'rerouted: {new.length:.0f} m to go' if blocked_ahead else f'shorter way open: {new.length:.0f} m to go'

    def _progress(self, x, y):
        r = self.route
        lo, hi = self.k, min(len(r.pts), self.k + 40)
        d = np.hypot(r.pts[lo:hi, 0] - x, r.pts[lo:hi, 1] - y)
        self.k = lo + int(np.argmin(d))
        return self.k, float(d.min())

    # ---- control step -----------------------------------------------------------
    def update(self, t, dt, x, y, yaw, v, perception, obstacles, w_meas=0.0):
        """Returns dict: cmd_v, cmd_w, status ('ACTIVE'|'ARRIVED'|'BLOCKED'), text, info."""
        r = self.route
        if r is None:
            return self._out(0.0, 0.0, 'BLOCKED', 'no route', {})
        k, off = self._progress(x, y)
        if off > 5.0:
            return self._out(0.0, 0.0, 'BLOCKED', 'off the planned route', {})
        s_now = float(r.s[k])
        front = s_now + FRONT
        for sid, st in perception.get('signals', {}).items():
            self.seen[sid] = (st, t)
        for p in perception.get('peds', []):
            self.ped_mem[p['id']] = (p, t)
        peds = []
        for pid, (p, ts) in list(self.ped_mem.items()):
            age = t - ts
            if age > PED_MEMORY_S:
                del self.ped_mem[pid]
            else:
                peds.append({'x': p['x'] + p['vx'] * age, 'y': p['y'] + p['vy'] * age})

        cands = []                                  # (speed limit, text)
        end_gap = r.length - s_now
        if end_gap < 1.0 and abs(v) < 0.3:
            return self._out(0.0, 0.0, 'ARRIVED', 'arrived', {'s': s_now, 'end': end_gap})
        cands.append((stop_speed(end_gap - 0.1), f'arriving ({end_gap:.0f} m)'))
        cands.append((float(r.vp[k]), None))
        nxt = []

        for f in r.features:
            if f['passed']:
                continue
            if f['type'] in ('stop', 'signal'):
                gap = f['s'] - front                                 # bumper to line
                if gap < -0.3:
                    f['passed'] = True
                    continue
                if gap > 70.0:
                    break
                nxt.append(('stop sign' if f['type'] == 'stop' else 'signal', gap))
                target = f['s'] - FRONT - STOP_BUFFER
                if f['type'] == 'stop':
                    if not f['released']:
                        cands.append((stop_speed(target - s_now), f'stop sign ({max(gap, 0):.0f} m)'))
                        if target - s_now < 1.0 and abs(v) < 0.15:
                            f['dwell'] += dt
                            cands[-1] = (0.0, f"stopped at stop sign {f['dwell']:.1f}/{DWELL_S:.0f} s")
                            if f['dwell'] >= DWELL_S:
                                f['released'] = True
                else:
                    st, ts = self.seen.get(f['id'], (None, -1e9))
                    if t - ts > SIGNAL_MEMORY_S:
                        st = None
                    # A yellow gets one stop/go decision, then we stick to it (otherwise a car that eases
                    # off late could flip to "go" and cross the line just as the light turns red).
                    if st == 'GREEN':
                        f['decision'] = None
                    elif st == 'YELLOW':
                        if f.get('decision') is None:
                            can_stop = gap - STOP_BUFFER >= v * v / (2 * A_YELLOW)
                            f['decision'] = 'stop' if can_stop else 'go'
                        st = 'RED' if f['decision'] == 'stop' else 'GREEN'
                    elif st == 'RED' and f.get('decision') == 'go':
                        st = 'GREEN'                                  # committed on yellow, already too close to stop
                    if st == 'RED' or (st is None and gap < 30.0):
                        why = 'red light' if st == 'RED' else 'signal not visible'
                        cands.append((stop_speed(target - s_now), f'{why} ({max(gap, 0):.0f} m)'))
                        if target - s_now < 1.0 and abs(v) < 0.15:
                            cands[-1] = (0.0, f'waiting at {why}')
            else:                                                   # crosswalk
                if f['sb'] < s_now - FRONT - 0.5:
                    f['passed'] = True
                    continue
                gap = f['sa'] - front
                if gap > 40.0:
                    break
                hazard, caution = self._ped_state(f['cw'], peds)
                if hazard and gap > -1.0:       # just past the edge: still stop rather than drive on into them
                    cands.append((stop_speed(max(0.0, f['sa'] - FRONT - CW_BUFFER - s_now)), 'yielding to pedestrian'))
                elif (caution or hazard) and gap < 45.0:
                    cap = math.sqrt(CAUTION_V ** 2 + 2 * A_C * max(0.0, gap - CW_BUFFER - 1.5))
                    cands.append((cap, 'pedestrian near crosswalk'))
                if gap > -0.3:
                    nxt.append(('crosswalk', gap))

        # lidar: anything on the planned path that nothing above explained
        hit = self._obstacle_s(k, obstacles)
        if hit is not None:
            cands.append((stop_speed(hit - FRONT - 1.5 - s_now), 'obstacle ahead'))

        v_t, text = min(((c[0], c[1]) for c in cands), key=lambda c: c[0])
        limit = float(r.limit[k])
        if text is None:
            text = f'cruising, limit {limit:.0f} m/s' if v_t >= limit - 0.5 else 'slowing for curve/zone'
        status = 'ACTIVE'
        if text.startswith('obstacle') and abs(v) < 0.1:
            self.blocked_t += dt
            if self.blocked_t > 20.0:
                return self._out(0.0, 0.0, 'BLOCKED', 'obstacle ahead', {})
        else:
            self.blocked_t = 0.0

        ld = min(9.0, max(3.0, 2.0 + 0.6 * abs(v)))
        j = min(int(np.searchsorted(r.s, s_now + ld)), len(r.pts) - 1)
        tx, ty = r.pts[j]
        alpha = wrap(math.atan2(ty - y, tx - x) - yaw)
        dist = max(math.hypot(tx - x, ty - y), 1.0)
        v_ref = max(abs(v), min(v_t, 1.0))
        curv = 2.0 * math.sin(alpha) / dist
        w = v_ref * curv
        info = {'s': round(s_now, 1), 'end': round(end_gap, 1), 'v_target': round(v_t, 2), 'curv': round(curv, 4), 'limit': limit,
                'next': [{'type': a, 'dist': round(b, 1)} for a, b in nxt[:3]]}
        out = self._out(v_t, w, status, text, info)
        out['curv'] = curv
        return out

    # ---- helpers ------------------------------------------------------------------
    @staticmethod
    def _ped_state(cw, peds):
        hazard = caution = False
        for p in peds:
            rx, ry = p['x'] - cw['cx'], p['y'] - cw['cy']
            w, u = rx * cw['wx'] + ry * cw['wy'], rx * cw['ax'] + ry * cw['ay']
            if abs(w) <= HAZARD_W and abs(u) <= HAZARD_U:
                hazard = True
            elif abs(w) <= CAUTION_W and abs(u) <= CAUTION_U:
                caution = True
        return hazard, caution

    def _obstacle_s(self, k, obstacles):
        if obstacles is None or len(obstacles) == 0:
            return None
        r = self.route
        hi = min(len(r.pts), k + 90)
        P = r.pts[k:hi]
        d = np.hypot(obstacles[:, None, 0] - P[None, :, 0], obstacles[:, None, 1] - P[None, :, 1])
        close = (d < 1.3).any(axis=0)
        if not close.any():
            return None
        return float(r.s[k + int(np.argmax(close))])

    @staticmethod
    def _out(v, w, status, text, info):
        return {'cmd_v': v, 'cmd_w': w, 'status': status, 'text': text, 'info': info}
