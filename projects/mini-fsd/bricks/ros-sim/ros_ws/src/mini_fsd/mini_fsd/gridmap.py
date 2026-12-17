"""Occupancy grid: collision checks and lidar raycasting. Pure numpy.

Grid arrays are indexed [iy, ix] with iy growing upward (row 0 = bottom of the map).
"""
import math

import numpy as np


class GridMap:
    def __init__(self, occ, resolution, origin=(0.0, 0.0)):
        self.occ = np.asarray(occ, dtype=bool)
        self.res = float(resolution)
        self.ox, self.oy = float(origin[0]), float(origin[1])
        self.h, self.w = self.occ.shape

    def world_to_cell(self, x, y):
        return int(math.floor((x - self.ox) / self.res)), int(math.floor((y - self.oy) / self.res))

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.w and 0 <= iy < self.h

    def is_occupied(self, x, y):
        ix, iy = self.world_to_cell(x, y)
        return (not self.in_bounds(ix, iy)) or bool(self.occ[iy, ix])

    def circle_collides(self, x, y, radius, samples=12):
        """True if a disc of `radius` centred at (x, y) touches an occupied cell."""
        if self.is_occupied(x, y):
            return True
        for k in range(samples):
            a = 2.0 * math.pi * k / samples
            if self.is_occupied(x + radius * math.cos(a), y + radius * math.sin(a)):
                return True
        return False

    def raycast(self, x, y, yaw, rel_angles, max_range):
        """Range along each ray; `max_range` where nothing is hit. Outside the map counts as a wall."""
        step = self.res * 0.5
        r = np.arange(step, max_range + step, step)
        a = yaw + np.asarray(rel_angles)
        xs = x + np.outer(np.cos(a), r)
        ys = y + np.outer(np.sin(a), r)
        ix = np.floor((xs - self.ox) / self.res).astype(int)
        iy = np.floor((ys - self.oy) / self.res).astype(int)
        inb = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        hit = np.ones(inb.shape, dtype=bool)
        hit[inb] = self.occ[iy[inb], ix[inb]]
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        return np.where(any_hit, r[first], max_range)


def raycast_circles(x, y, yaw, rel_angles, circles, max_range):
    """Range to the nearest circle (cx, cy, r) along each ray; `max_range` where none is hit."""
    out = np.full(len(rel_angles), float(max_range))
    if not circles:
        return out
    a = yaw + np.asarray(rel_angles)
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    c = np.asarray(circles, dtype=float)
    fx, fy = x - c[:, 0][None, :], y - c[:, 1][None, :]
    b = fx * dx + fy * dy
    disc = b * b - (fx * fx + fy * fy - c[:, 2][None, :] ** 2)
    t = -b - np.sqrt(np.where(disc >= 0, disc, np.nan))
    t = np.where((disc >= 0) & (t > 0), t, np.inf)
    return np.minimum(out, t.min(axis=1))
