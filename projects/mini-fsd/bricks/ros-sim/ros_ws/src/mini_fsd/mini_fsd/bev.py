"""Observation for the learned driver: a bird's-eye image around the car plus a few scalars.

The contract (SPEC) is the only thing the model knows about the world, and it is written into the model file:
    ego pose + speed, the planned route (with speed limits), the semantic map layer (road, stop lines, crosswalks),
    detections (signal colours, pedestrians) and lidar returns.
Nothing here touches simulator internals, so a 3D sim (Gazebo + a camera detector) that supplies the same inputs
can drive the same model. Pure numpy.
"""
import math

import numpy as np

from mini_fsd import world as world_mod

SPEC = {
    'version': 1,
    'res': 0.5,            # metres per cell
    'n': 64,               # image is n x n
    'fwd': 22.0,           # metres ahead of the car at the top edge (10 m behind at the bottom, +-16 m sideways)
    'channels': ['road', 'route', 'stop_sign', 'sig_red', 'sig_yellow', 'sig_green', 'sig_unknown',
                 'crosswalk', 'ped', 'lidar'],
    'scalars': ['speed', 'rest', 'since_dwell', 'to_end', 'yaw_rate'],
}
RES, N, FWD = SPEC['res'], SPEC['n'], SPEC['fwd']
LAT = N * RES / 2.0
C, S = len(SPEC['channels']), len(SPEC['scalars'])
CH = {name: i for i, name in enumerate(SPEC['channels'])}
GRES = 0.5                                   # resolution of the static map rasters
SIGNAL_MEMORY_S, PED_MEMORY_S, DWELL_S = 1.0, 1.5, 2.0


class Noise:
    """Imperfect perception for training: misses and jitter, as a real detector would produce."""

    def __init__(self, seed=0, ped_dropout=0.05, pos_sigma=0.25, lidar_dropout=0.15, signal_dropout=0.03):
        self.rng = np.random.default_rng(seed)
        self.ped_dropout, self.pos_sigma = ped_dropout, pos_sigma
        self.lidar_dropout, self.signal_dropout = lidar_dropout, signal_dropout


def _bar(line, half=1.75, step=0.25):
    """World points along a stop line (across the lane)."""
    ax, ay = -math.sin(line['yaw']), math.cos(line['yaw'])
    u = np.arange(-half, half + 1e-6, step)
    return np.stack([line['x'] + ax * u, line['y'] + ay * u], axis=1)


class ObsBuilder:
    def __init__(self, world, noise=None):
        self.noise = noise
        self.F = np.repeat((FWD - (np.arange(N) + 0.5) * RES)[:, None], N, axis=1)
        self.L = np.repeat((LAT - (np.arange(N) + 0.5) * RES)[None, :], N, axis=0)
        self.ny, self.nx = int(world.H / GRES), int(world.W / GRES)
        gx = (np.arange(self.nx) + 0.5) * GRES
        gy = (np.arange(self.ny) + 0.5) * GRES
        xx, yy = np.meshgrid(gx, gy)
        xs, ys, half = world_mod.XS, world_mod.YS, world_mod.HALF
        inx = (xx >= xs[0] - half) & (xx <= xs[-1] + half)
        iny = (yy >= ys[0] - half) & (yy <= ys[-1] + half)
        hor = np.zeros_like(xx, dtype=bool)
        ver = np.zeros_like(xx, dtype=bool)
        for yc in ys:
            hor |= np.abs(yy - yc) <= half
        for xc in xs:
            ver |= np.abs(xx - xc) <= half
        self.road = (inx & hor) | (iny & ver)
        self.stop = np.zeros_like(self.road)
        for sl in world.stop_lines:
            if sl['kind'] == 'stop':
                for dx in (-0.25, 0.0, 0.25):
                    p = _bar(sl) + np.array([math.cos(sl['yaw']), math.sin(sl['yaw'])]) * dx
                    ix, iy = (p[:, 0] / GRES).astype(int), (p[:, 1] / GRES).astype(int)
                    self.stop[np.clip(iy, 0, self.ny - 1), np.clip(ix, 0, self.nx - 1)] = True
        self.cross = np.zeros_like(self.road)
        for cw in world.crosswalks:
            rx, ry = xx - cw['cx'], yy - cw['cy']
            w = rx * cw['wx'] + ry * cw['wy']
            u = rx * cw['ax'] + ry * cw['ay']
            self.cross |= (np.abs(w) <= cw['half_w']) & (np.abs(u) <= cw['half_u'])
        self.signal_bars = {sl['id']: (_bar(sl), (sl['x'], sl['y'])) for sl in world.stop_lines if sl['kind'] == 'signal'}
        self.reset()

    def reset(self):
        self.seen, self.ped_mem = {}, {}
        self.rest, self.since = 0.0, 20.0

    # ---- helpers -----------------------------------------------------------------
    @staticmethod
    def _cells(px, py, x, y, cth, sth):
        dx, dy = np.asarray(px) - x, np.asarray(py) - y
        f, l = dx * cth + dy * sth, -dx * sth + dy * cth
        r, c = np.floor((FWD - f) / RES).astype(int), np.floor((LAT - l) / RES).astype(int)
        m = (r >= 0) & (r < N) & (c >= 0) & (c < N)
        return r[m], c[m], m

    def _stamp(self, plane, r, c, value=255, spread=0):
        for dr in range(-spread, spread + 1):
            for dc in range(-spread, spread + 1):
                rr, cc = r + dr, c + dc
                ok = (rr >= 0) & (rr < N) & (cc >= 0) & (cc < N)
                plane[rr[ok], cc[ok]] = value if np.isscalar(value) else value[ok]

    # ---- observation ----------------------------------------------------------------
    def build(self, route, k, x, y, yaw, v, w, t, dt, perception, points):
        """Returns (image uint8 (C, N, N), scalars float32 (S,))."""
        nz = self.noise
        cth, sth = math.cos(yaw), math.sin(yaw)
        img = np.zeros((C, N, N), dtype=np.uint8)
        X, Y = x + self.F * cth - self.L * sth, y + self.F * sth + self.L * cth
        ix, iy = np.floor(X / GRES).astype(int), np.floor(Y / GRES).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ixc, iyc = np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)
        for name, raster in (('road', self.road), ('stop_sign', self.stop), ('crosswalk', self.cross)):
            img[CH[name]] = (raster[iyc, ixc] & ok) * 255

        hi = min(len(route.pts), k + 90)                                   # the route ahead, valued by speed limit
        r, c, m = self._cells(route.pts[k:hi, 0], route.pts[k:hi, 1], x, y, cth, sth)
        self._stamp(img[CH['route']], r, c, (route.limit[k:hi][m] / 10.0 * 255).astype(np.uint8), spread=0)
        for dc in (-1, 1):
            self._stamp(img[CH['route']], r, c + dc, (route.limit[k:hi][m] / 10.0 * 255).astype(np.uint8))

        for sid, st in (perception.get('signals') or {}).items():          # signal colours, remembered briefly
            if nz and nz.rng.random() < nz.signal_dropout:
                continue
            self.seen[sid] = (st, t)
        for sid, (bar, centre) in self.signal_bars.items():
            if math.hypot(centre[0] - x, centre[1] - y) > 40.0:
                continue
            st, ts = self.seen.get(sid, (None, -1e9))
            plane = {'RED': 'sig_red', 'YELLOW': 'sig_yellow', 'GREEN': 'sig_green'}.get(st) if t - ts <= SIGNAL_MEMORY_S else None
            r, c, _ = self._cells(bar[:, 0], bar[:, 1], x, y, cth, sth)
            self._stamp(img[CH[plane or 'sig_unknown']], r, c)

        for p in perception.get('peds') or []:                              # pedestrians, remembered and extrapolated
            if nz and nz.rng.random() < nz.ped_dropout:
                continue
            q = dict(p)
            if nz:
                q['x'], q['y'] = p['x'] + nz.rng.normal(0, nz.pos_sigma), p['y'] + nz.rng.normal(0, nz.pos_sigma)
            self.ped_mem[p['id']] = (q, t)
        for pid, (p, ts) in list(self.ped_mem.items()):
            age = t - ts
            if age > PED_MEMORY_S:
                del self.ped_mem[pid]
                continue
            r, c, _ = self._cells([p['x'] + p['vx'] * age], [p['y'] + p['vy'] * age], x, y, cth, sth)
            self._stamp(img[CH['ped']], r, c, spread=1)

        if points is not None and len(points):
            pts = points
            if nz:
                pts = pts[nz.rng.random(len(pts)) >= nz.lidar_dropout]
            r, c, _ = self._cells(pts[:, 0], pts[:, 1], x, y, cth, sth)
            self._stamp(img[CH['lidar']], r, c)

        self.rest = self.rest + dt if abs(v) < 0.1 else 0.0                 # time at rest and distance since a full stop
        self.since = 0.0 if self.rest >= DWELL_S else min(20.0, self.since + abs(v) * dt)
        to_end = (route.length - float(route.s[k])) / 60.0
        sc = np.array([v / 10.0, min(self.rest, 3.0) / 3.0, self.since / 20.0, min(max(to_end, 0.0), 1.0),
                       max(-1.5, min(1.5, w))], dtype=np.float32)
        return img, sc
