"""Traffic-rule checker. Judges the car the same way whether FSD or a human is driving."""
import math

from mini_fsd.vehicle import HALF_LEN
from mini_fsd.world import CW_R0, CW_R1, HALF, right_of, DIRS

KINDS = ('red_light', 'stop_sign', 'yield', 'speeding', 'off_road', 'collision')
LABEL = {'red_light': 'Ran a red light', 'stop_sign': 'Rolled through a stop sign',
         'yield': 'Failed to yield to a pedestrian', 'speeding': 'Speeding',
         'off_road': 'Left the road', 'collision': 'Collision'}


class RuleChecker:
    def __init__(self, world):
        self.world = world
        self.counts = {k: 0 for k in KINDS}
        self.events = []                       # newest last, capped
        self.prev_s, self.min_v, self.cool = {}, {}, {}
        self.speeding_t = self.off_t = 0.0

    def _fire(self, t, kind, where, cooldown=4.0):
        key = (kind, where)
        if t - self.cool.get(key, -1e9) < cooldown:
            return None
        self.cool[key] = t
        self.counts[kind] += 1
        ev = {'t': round(t, 1), 'kind': kind, 'text': f'{LABEL[kind]} ({where})'}
        self.events.append(ev)
        del self.events[:-6]
        return ev

    def report_collision(self, t, what):
        return self._fire(t, 'collision', what, cooldown=3.0)

    def update(self, t, dt, x, y, yaw, v, signal_states, peds):
        new = []
        fx, fy = x + HALF_LEN * math.cos(yaw), y + HALF_LEN * math.sin(yaw)
        # stop lines: red lights and stop signs, judged when the front bumper crosses the line
        for s in self.world.stop_lines:
            d = DIRS[s['d']]
            rx, ry = right_of(s['d'])
            rel = (fx - s['x'], fy - s['y'])
            along, lat = rel[0] * d[0] + rel[1] * d[1], rel[0] * rx + rel[1] * ry
            in_lane = abs(lat) < 2.4 and math.cos(yaw - s['yaw']) > 0.5
            sid = s['id']
            if in_lane and -3.0 < along < 0.0:          # a stop only counts within 3 m of the line
                self.min_v[sid] = min(self.min_v.get(sid, 99.0), abs(v))
            elif along < -3.0 or not in_lane:
                self.min_v.pop(sid, None)
            prev = self.prev_s.get(sid)                  # a car first seen already past the line did not cross it
            if in_lane and prev is not None and prev < 0.0 <= along:
                if s['kind'] == 'signal' and signal_states.get(sid) == 'RED':
                    new.append(self._fire(t, 'red_light', sid))
                elif s['kind'] == 'stop' and self.min_v.get(sid, 99.0) > 0.5:
                    new.append(self._fire(t, 'stop_sign', sid))
                self.min_v.pop(sid, None)
            self.prev_s[sid] = along
        # crosswalks: driving into one while a pedestrian is on the road part of it
        if abs(v) > 0.5:
            for cw in self.world.crosswalks:
                rel = (fx - cw['cx'], fy - cw['cy'])
                w, u = rel[0] * cw['wx'] + rel[1] * cw['wy'], rel[0] * cw['ax'] + rel[1] * cw['ay']
                if abs(w) <= cw['half_w'] + 0.2 and abs(u) <= HALF + 0.3:
                    for p in peds:
                        pr = (p['x'] - cw['cx'], p['y'] - cw['cy'])
                        pw, pu = pr[0] * cw['wx'] + pr[1] * cw['wy'], pr[0] * cw['ax'] + pr[1] * cw['ay']
                        if abs(pw) <= cw['half_w'] + 0.6 and abs(pu) <= HALF + 0.5 and abs(pu - u) <= 2.4:
                            new.append(self._fire(t, 'yield', cw['id']))
                            break
        # speeding (sustained) and leaving the road (sustained)
        limit = self.world.limit_at(x, y)
        self.speeding_t = self.speeding_t + dt if v > limit + 1.0 else 0.0
        if self.speeding_t > 1.5:
            new.append(self._fire(t, 'speeding', f'{v:.1f} in {limit:.1f} m/s', cooldown=6.0))
        self.off_t = self.off_t + dt if not self.world.on_road(x, y) else 0.0
        if self.off_t > 1.0:
            new.append(self._fire(t, 'off_road', 'kerb', cooldown=5.0))
        return [e for e in new if e]
