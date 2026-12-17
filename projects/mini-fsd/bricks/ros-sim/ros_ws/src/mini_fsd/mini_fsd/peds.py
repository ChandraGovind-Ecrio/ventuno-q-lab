"""Pedestrians that cross at marked crosswalks, and what the car can perceive of them and the signals."""
import math
import random

from mini_fsd.world import CW_PED_HALF

SPEED = 1.3


class PedSim:
    """Pedestrians at crosswalks: one arrives at a kerb, waits 3-8 s, crosses, then leaves; later another arrives.

    Nobody appears right next to a moving car (a spawn is postponed while the car is within SPAWN_CLEAR metres).
    """

    SPAWN_CLEAR = 14.0

    def __init__(self, world, n=14, seed=3):
        self.rnd = random.Random(seed)
        self.peds = []
        for k, cw in enumerate(self.rnd.sample(world.crosswalks, min(n, len(world.crosswalks)))):
            self.peds.append({'id': f'P{k}', 'cw': cw, 'u': 0.0, 'dir': 0, 'state': 'absent',
                              'timer': self.rnd.uniform(0.5, 20.0), 'off': 0.0, 'vel': 0.0})

    def _spawn(self, p):
        side = self.rnd.choice((-1, 1))
        p.update(u=side * CW_PED_HALF, dir=-side, state='wait', timer=self.rnd.uniform(3.0, 8.0),
                 off=self.rnd.uniform(-0.7, 0.7), vel=0.0)

    def step(self, dt, car=None):
        for p in self.peds:
            if p['state'] == 'absent':
                p['timer'] -= dt
                if p['timer'] <= 0:
                    cw = p['cw']
                    if car is not None and math.hypot(car[0] - cw['cx'], car[1] - cw['cy']) < self.SPAWN_CLEAR:
                        p['timer'] = 1.0
                    else:
                        self._spawn(p)
            elif p['state'] == 'wait':
                p['timer'] -= dt
                if p['timer'] <= 0:
                    p['state'] = 'cross'
                    p['vel'] = p['dir'] * SPEED
            else:
                p['u'] += p['vel'] * dt
                if abs(p['u']) >= CW_PED_HALF and p['u'] * p['dir'] > 0:      # reached the far kerb: walks away
                    p.update(u=p['dir'] * CW_PED_HALF, state='absent', vel=0.0, timer=self.rnd.uniform(6.0, 25.0))

    def snapshot(self):
        out = []
        for p in self.peds:
            if p['state'] == 'absent':
                continue
            cw = p['cw']
            out.append({'id': p['id'], 'x': cw['cx'] + cw['ax'] * p['u'] + cw['wx'] * p['off'],
                        'y': cw['cy'] + cw['ay'] * p['u'] + cw['wy'] * p['off'],
                        'vx': cw['ax'] * p['vel'], 'vy': cw['ay'] * p['vel'], 'state': p['state']})
        return out


def perceive(world, x, y, yaw, signal_states, peds, t, rng=45.0, fov=math.radians(80), ped_fov=math.radians(115)):
    """What the car's 'camera' reports: signal colours it can see and pedestrians in front of it.

    This is the only way FSD learns signal colours. A real camera + detector would produce the same message.
    """
    def visible(px, py, max_range, fov=fov):
        dx, dy = px - x, py - y
        d = math.hypot(dx, dy)
        if d > max_range or d < 0.5:
            return d < 0.5
        return abs(math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))) <= fov

    sig = {}
    for s in world.stop_lines:
        if s['kind'] != 'signal':
            continue
        facing = math.cos(s['yaw'] - yaw) > 0.5            # the head that faces my lane, ahead of me
        if facing and visible(s['hx'], s['hy'], rng):
            sig[s['id']] = signal_states[s['id']]
    seen = [dict(p) for p in peds if visible(p['x'], p['y'], 40.0, ped_fov)]   # surround view for people
    return {'t': t, 'signals': sig, 'peds': [{k: p[k] for k in ('id', 'x', 'y', 'vx', 'vy')} for p in seen]}
