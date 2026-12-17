#!/usr/bin/env python3
"""Render the current layout (MINI_FSD_LAYOUT) to a PNG using only numpy and zlib. Run inside the ROS image:
   docker run --rm -e MINI_FSD_LAYOUT=district -v bricks/ros-sim:/b:ro -v docs:/out --entrypoint python3 fsd-ros-sim:local /b/scripts/render_layout.py /out/layout_district.png
"""
import os
import struct
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ros_ws', 'src', 'mini_fsd'))
from mini_fsd import world as wm  # noqa: E402

S = 5.0                                   # pixels per metre
w = wm.World()
j = w.to_json()
Wp, Hp = int(w.W * S), int(w.H * S)
xx = (np.arange(Wp) + 0.5) / S
yy = (Hp - 1 - np.arange(Hp) + 0.5) / S      # row 0 is the top (largest y)
X, Y = np.meshgrid(xx, yy)
img = np.zeros((Hp, Wp, 3), dtype=np.uint8)
img[:] = (39, 48, 57)                          # ground


def rect(a, b, c, d, colour, grow=0.0):
    m = (X >= a - grow) & (X <= c + grow) & (Y >= b - grow) & (Y <= d + grow)
    img[m] = colour


for r in j['links'] + j['nodes']:
    rect(*r, (75, 86, 102), grow=j['sidewalk'])                 # pavements
for k, (x0, y0, x1, y1, h) in enumerate(j['buildings']):
    shade = int(80 + (h - 6) / 16 * 40)
    rect(x0, y0, x1, y1, (shade, shade + 8, shade + 20))        # buildings
for r in j['links'] + j['nodes']:
    rect(*r, (28, 32, 39))                                      # asphalt
for ax, ay, bx, by in j['links']:                               # dashed centre lines
    if bx - ax > by - ay:
        m = (np.abs(Y - (ay + by) / 2) < 0.12) & (X >= ax) & (X <= bx) & (((X * 0.5) % 1.0) < 0.5)
    else:
        m = (np.abs(X - (ax + bx) / 2) < 0.12) & (Y >= ay) & (Y <= by) & (((Y * 0.5) % 1.0) < 0.5)
    img[m] = (217, 184, 74)
for c in j['crosswalks']:                                       # zebra crossings
    rx, ry = X - c['cx'], Y - c['cy']
    wv, uv = rx * c['wx'] + ry * c['wy'], rx * c['ax'] + ry * c['ay']
    m = (np.abs(wv) <= c['half_w']) & (np.abs(uv) <= c['half_u']) & ((uv + 10.0) % 1.0 < 0.5)
    img[m] = (216, 221, 230)
import math  # noqa: E402
for s in j['stop_lines']:                                       # stop lines, stop signs, signal heads
    rx, ry = X - s['x'], Y - s['y']
    c, sn = math.cos(s['yaw']), math.sin(s['yaw'])
    a, b = rx * c + ry * sn, -rx * sn + ry * c
    img[(np.abs(a) < 0.25) & (np.abs(b) < 1.7)] = (230, 233, 239)
    if s['kind'] == 'stop':
        img[((X - s['sx']) ** 2 + (Y - s['sy']) ** 2) < 0.9 ** 2] = (217, 54, 54)
    else:
        img[((X - s['hx']) ** 2 + (Y - s['hy']) ** 2) < 0.8 ** 2] = (63, 185, 80)
for z in j['zones']:                                            # speed-limit signs
    img[(np.abs(X - z['x']) < 0.8) & (np.abs(Y - z['y']) < 1.0)] = (255, 255, 255)
sx, sy, _ = j['start']                                          # where the car starts
img[((X - sx) ** 2 + (Y - sy) ** 2) < 1.6 ** 2] = (47, 129, 247)

raw = b''.join(b'\x00' + img[r].tobytes() for r in range(Hp))
def chunk(t, d):
    return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
with open(sys.argv[1], 'wb') as f:
    f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', Wp, Hp, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))
print('wrote', sys.argv[1], '(%d x %d px, layout %s)' % (Wp, Hp, wm.LAYOUT))
