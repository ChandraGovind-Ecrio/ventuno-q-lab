"""City world: roads, lane graph, stop signs, signals, crosswalks, buildings, speed zones.

Pure python/numpy (no ROS). Deterministic: the sim, the planner and the tests all build the same world.
Right-hand traffic. Coordinates in metres, origin bottom-left, x east, y north.
"""
import heapq
import math
import random

import numpy as np

from mini_fsd.gridmap import GridMap

# ---- layout ---------------------------------------------------------------
W, H = 112.0, 72.0
XS = (14.0, 42.0, 70.0, 98.0)          # vertical road centre lines  (i)
YS = (12.0, 36.0, 60.0)                # horizontal road centre lines (j)
HALF = 3.5                             # road half width (two 3.5 m lanes)
LANE = 1.75                            # lane centre offset from the road centre line
NODE_R = 7.5                           # lane-graph junction nodes sit this far from an intersection centre
STOP_R = 7.2                           # stop line distance from the intersection centre
CW_R0, CW_R1 = 4.1, 6.5                # crosswalk spans this distance range from the centre along a leg
CW_PED_HALF = 5.0                      # pedestrians walk +-5 m across (road half width + kerb)
SIDEWALK = 2.5
GRID_RES = 0.25

DIRS = {'E': (1.0, 0.0), 'N': (0.0, 1.0), 'W': (-1.0, 0.0), 'S': (0.0, -1.0)}
YAW = {'E': 0.0, 'N': math.pi / 2, 'W': math.pi, 'S': -math.pi / 2}
LEFT = {'E': 'N', 'N': 'W', 'W': 'S', 'S': 'E'}
RIGHT = {v: k for k, v in LEFT.items()}
OPP = {'E': 'W', 'N': 'S', 'W': 'E', 'S': 'N'}

LIMIT_ROAD, LIMIT_STRAIGHT, LIMIT_TURN, LIMIT_ZONE = 8.0, 6.0, 4.0, 4.5   # m/s
SIGNAL_INTERSECTIONS = {(1, 1), (2, 0), (2, 2), (3, 1)}                   # everything else is a stop sign
ZONE_EDGES = {(1, 1, 'E'), (2, 1, 'W')}                                   # slow zone: road leaving (i, j) heading d
GREEN_S, YELLOW_S, ALL_RED_S = 10.0, 3.0, 1.5
CYCLE_S = 2 * (GREEN_S + YELLOW_S + ALL_RED_S)


def right_of(d):
    dx, dy = DIRS[d]
    return (dy, -dx)


def lane_pt(i, j, d, r):
    """Point on the lane of heading d, r metres along d from the intersection (i, j) centre."""
    dx, dy = DIRS[d]
    rx, ry = right_of(d)
    return (XS[i] + dx * r + rx * LANE, YS[j] + dy * r + ry * LANE)


def neighbour(i, j, d):
    dx, dy = DIRS[d]
    i2, j2 = i + int(dx), j + int(dy)
    return (i2, j2) if 0 <= i2 < len(XS) and 0 <= j2 < len(YS) else None


class Edge:
    __slots__ = ('idx', 'a', 'b', 'pts', 'kind', 'limit', 'length', 'key')

    def __init__(self, idx, a, b, pts, kind, limit, key):
        self.idx, self.a, self.b, self.kind, self.limit, self.key = idx, a, b, kind, limit, key
        self.pts = np.asarray(pts, dtype=float)
        self.length = float(np.hypot(*np.diff(self.pts, axis=0).T).sum())


def _line(p0, p1, step=0.5):
    n = max(1, int(math.ceil(math.dist(p0, p1) / step)))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return np.array(p0) * (1 - t) + np.array(p1) * t


def _bezier(p0, p1, p2, step=0.5):
    approx = math.dist(p0, p1) + math.dist(p1, p2)
    n = max(2, int(math.ceil(approx / step)))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


class World:
    def __init__(self, seed=7):
        self.W, self.H = W, H
        self.nodes, self.edges, self.out_edges = {}, [], {}
        self.control = {(i, j): ('signal' if (i, j) in SIGNAL_INTERSECTIONS else 'stop')
                        for i in range(len(XS)) for j in range(len(YS))}
        rnd = random.Random(seed)
        self.sig_offset = {k: rnd.uniform(0, CYCLE_S) for k, c in self.control.items() if c == 'signal'}
        self._build_lanes()
        self._build_features()
        self._build_buildings(rnd)
        self._index()
        self.grid = self._build_grid()
        self.start_pose = (*lane_pt(0, 0, 'E', NODE_R + 6.0), 0.0)

    # ---- lane graph ------------------------------------------------------
    def _node(self, key):
        if key not in self.nodes:
            self.nodes[key] = len(self.nodes)
            self.out_edges[self.nodes[key]] = []
        return self.nodes[key]

    def _add_edge(self, a, b, pts, kind, limit, key):
        e = Edge(len(self.edges), a, b, pts, kind, limit, key)
        self.edges.append(e)
        self.out_edges[a].append(e.idx)

    def _build_lanes(self):
        for i in range(len(XS)):
            for j in range(len(YS)):
                for d in DIRS:
                    nb = neighbour(i, j, d)
                    if nb:   # road segment leaving (i, j) towards d
                        a = self._node((i, j, d, 'out'))
                        b = self._node((*nb, d, 'in'))
                        limit = LIMIT_ZONE if (i, j, d) in ZONE_EDGES else LIMIT_ROAD
                        self._add_edge(a, b, _line(lane_pt(i, j, d, NODE_R), lane_pt(*nb, d, -NODE_R)),
                                       'road', limit, (i, j, d))
        for i in range(len(XS)):
            for j in range(len(YS)):
                for d_in in DIRS:
                    if not neighbour(i, j, OPP[d_in]):
                        continue
                    for turn, d_out in (('straight', d_in), ('left', LEFT[d_in]), ('right', RIGHT[d_in])):
                        if not neighbour(i, j, d_out):
                            continue
                        p0, p2 = lane_pt(i, j, d_in, -NODE_R), lane_pt(i, j, d_out, NODE_R)
                        if turn == 'straight':
                            pts, limit = _line(p0, p2), LIMIT_STRAIGHT
                        else:
                            p1 = (p2[0], p0[1]) if d_in in 'EW' else (p0[0], p2[1])
                            pts, limit = _bezier(p0, p1, p2), LIMIT_TURN
                        self._add_edge(self._node((i, j, d_in, 'in')), self._node((i, j, d_out, 'out')),
                                       pts, turn, limit, (i, j, d_in, d_out))

    # ---- signs, signals, crosswalks ---------------------------------------
    def _build_features(self):
        self.stop_lines, self.crosswalks, self.zone_signs = [], [], []
        for i in range(len(XS)):
            for j in range(len(YS)):
                xc, yc = XS[i], YS[j]
                for d in DIRS:
                    if neighbour(i, j, OPP[d]):     # a lane arrives at (i, j) heading d
                        px, py = lane_pt(i, j, d, -STOP_R)
                        rx, ry = right_of(d)
                        self.stop_lines.append({
                            'id': f'I{i}{j}{d}', 'i': i, 'j': j, 'd': d, 'kind': self.control[(i, j)],
                            'x': px, 'y': py, 'yaw': YAW[d],
                            'sx': px + rx * (LANE + 2.3), 'sy': py + ry * (LANE + 2.3),     # stop sign (near side)
                            'hx': lane_pt(i, j, d, CW_R1 + 0.5)[0] + rx * 2.3,               # signal head (far side)
                            'hy': lane_pt(i, j, d, CW_R1 + 0.5)[1] + ry * 2.3})
                    nb = neighbour(i, j, d)
                    if nb:                           # a leg leaves (i, j) towards d: crosswalk on it
                        dx, dy = DIRS[d]
                        rm = (CW_R0 + CW_R1) / 2
                        self.crosswalks.append({
                            'id': f'C{i}{j}{d}', 'i': i, 'j': j, 'leg': d,
                            'cx': xc + dx * rm, 'cy': yc + dy * rm,      # rectangle centre
                            'wx': dx, 'wy': dy,                          # along the leg
                            'ax': -dy, 'ay': dx,                         # across the road
                            'half_w': (CW_R1 - CW_R0) / 2, 'half_u': HALF})
                        if (i, j, d) in ZONE_EDGES:
                            rx, ry = right_of(d)
                            px, py = lane_pt(i, j, d, NODE_R + 1.0)
                            self.zone_signs.append({'x': px + rx * (LANE + 2.3), 'y': py + ry * (LANE + 2.3),
                                                    'limit': LIMIT_ZONE})
        self.stop_line_by_id = {s['id']: s for s in self.stop_lines}
        self.crosswalk_by_id = {c['id']: c for c in self.crosswalks}

    def signal_state(self, i, j, d, t):
        c = (t + self.sig_offset[(i, j)]) % CYCLE_S
        if d in 'NS':
            c = (c + CYCLE_S / 2) % CYCLE_S
        if c < GREEN_S:
            return 'GREEN'
        return 'YELLOW' if c < GREEN_S + YELLOW_S else 'RED'

    def signal_states(self, t):
        return {s['id']: self.signal_state(s['i'], s['j'], s['d'], t) for s in self.stop_lines if s['kind'] == 'signal'}

    # ---- buildings and occupancy -------------------------------------------
    def _build_buildings(self, rnd):
        b, m = [], HALF + SIDEWALK
        x_lo, x_hi, y_lo, y_hi = XS[0] - m, XS[-1] + m, YS[0] - m, YS[-1] + m
        for i in range(len(XS) - 1):
            for j in range(len(YS) - 1):
                b.append([XS[i] + m, YS[j] + m, XS[i + 1] - m, YS[j + 1] - m])
        b += [[0.5, 0.5, x_lo, H - 0.5], [x_hi, 0.5, W - 0.5, H - 0.5],
              [x_lo, 0.5, x_hi, y_lo], [x_lo, y_hi, x_hi, H - 0.5]]
        self.buildings = [r + [round(rnd.uniform(6.0, 22.0), 1)] for r in b]

    def _build_grid(self):
        nx, ny = int(W / GRID_RES), int(H / GRID_RES)
        occ = np.zeros((ny, nx), dtype=bool)
        for x0, y0, x1, y1, _ in self.buildings:
            occ[int(y0 / GRID_RES):int(math.ceil(y1 / GRID_RES)), int(x0 / GRID_RES):int(math.ceil(x1 / GRID_RES))] = True
        occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
        return GridMap(occ, GRID_RES)

    def on_road(self, x, y):
        in_x = XS[0] - HALF <= x <= XS[-1] + HALF
        in_y = YS[0] - HALF <= y <= YS[-1] + HALF
        return (in_x and any(abs(y - yc) <= HALF for yc in YS)) or (in_y and any(abs(x - xc) <= HALF for xc in XS))

    # ---- spatial index, locate, route ---------------------------------------
    def _index(self):
        P, PE, PK, T = [], [], [], []
        for e in self.edges:
            d = np.diff(e.pts, axis=0)
            t = np.vstack([d, d[-1:]])
            t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
            P.append(e.pts); T.append(t)
            PE.append(np.full(len(e.pts), e.idx)); PK.append(np.arange(len(e.pts)))
        self.P, self.PE, self.PK, self.T = np.vstack(P), np.concatenate(PE), np.concatenate(PK), np.vstack(T)

    def locate(self, x, y, yaw=None):
        """Nearest lane point -> (edge idx, point idx, distance). With yaw, lanes pointing the wrong way cost more."""
        dist = np.hypot(self.P[:, 0] - x, self.P[:, 1] - y)
        cost = dist if yaw is None else dist + 6.0 * (1.0 - (self.T[:, 0] * math.cos(yaw) + self.T[:, 1] * math.sin(yaw)))
        n = int(np.argmin(cost))
        return int(self.PE[n]), int(self.PK[n]), float(dist[n])

    def limit_at(self, x, y):
        e, _, d = self.locate(x, y)
        return self.edges[e].limit if d < 5.0 else LIMIT_ROAD

    def route(self, start, goal):
        """Lane-graph route from (edge, k) to (edge, k). Returns (pts (M,2), edge id per point) or None."""
        (es, ks), (eg, kg) = start, goal
        E = self.edges
        if es == eg and kg > ks:
            return E[es].pts[ks:kg + 1], np.full(kg - ks + 1, es)
        src, dst = E[es].b, E[eg].a
        best, prev, heap = {src: 0.0}, {}, [(0.0, src)]
        while heap:
            c, n = heapq.heappop(heap)
            if n == dst:
                break
            if c > best.get(n, math.inf):
                continue
            for ei in self.out_edges[n]:
                e = E[ei]
                nc = c + e.length / e.limit
                if nc < best.get(e.b, math.inf):
                    best[e.b], prev[e.b] = nc, ei
                    heapq.heappush(heap, (nc, e.b))
        if dst not in best:
            return None
        mid, n = [], dst
        while n != src:
            mid.append(prev[n]); n = E[prev[n]].a
        mid.reverse()
        parts = [(E[es].pts[ks:], es)] + [(E[e].pts[1:], e) for e in mid] + [(E[eg].pts[1:kg + 1], eg)]
        pts = np.vstack([p for p, _ in parts if len(p)])
        eids = np.concatenate([np.full(len(p), e) for p, e in parts if len(p)])
        return pts, eids

    # ---- UI description -------------------------------------------------------
    def to_json(self):
        return {
            'W': W, 'H': H, 'xs': list(XS), 'ys': list(YS), 'half': HALF, 'sidewalk': SIDEWALK,
            'buildings': self.buildings,
            'crosswalks': [{k: c[k] for k in ('id', 'cx', 'cy', 'wx', 'wy', 'ax', 'ay', 'half_w', 'half_u')}
                           for c in self.crosswalks],
            'stop_lines': [{k: s[k] for k in ('id', 'kind', 'x', 'y', 'yaw', 'sx', 'sy', 'hx', 'hy')} for s in self.stop_lines],
            'zones': self.zone_signs,
            'start': list(self.start_pose),
        }
