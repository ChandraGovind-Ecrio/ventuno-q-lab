"""Collect (observation, expert action) pairs.

Round 0: the rules-based expert drives (beta = 1). DAgger rounds: the current learner drives with probability 1 - beta per
step while the expert, shadowing at every state, provides the label. Observations get perception noise.

    python training/collect.py --out data/round_0 --routes 120 --beta 1.0
    python training/collect.py --out data/round_1 --routes 120 --beta 0.5 --policy ros_ws/.../fsd_policy.npz
"""
import argparse
import math
import os
import random
import time
from multiprocessing import Pool

import numpy as np

import common
from mini_fsd import bev
from mini_fsd.behavior import Driver
from mini_fsd.learned import PolicyNet
from mini_fsd.sim_core import SimCore

DT = 0.05
_net_cache = {}


def rollout(job):
    idx, ped_seed, beta, policy_path, max_t, lag_mix, perturb = job
    world = common.world()
    start, goal = common.training_job(idx)
    if perturb:                                                  # begin off the lane centre and at an angle: recovery data
        pr = random.Random(idx + 99)
        if pr.random() < 0.8:
            off, dyaw = pr.uniform(-1.3, 1.3), pr.uniform(-0.8, 0.8)
            x0, y0, yaw0 = start
            cand = (x0 - math.sin(yaw0) * off, y0 + math.cos(yaw0) * off, yaw0 + dyaw)
            from mini_fsd.vehicle import Vehicle
            if not Vehicle(*cand).collides(world.grid, *cand) and world.locate(cand[0], cand[1])[2] < 3.0:
                start = cand
    sim = SimCore(world, seed=ped_seed, start=start)
    veh = sim.veh
    expert = Driver(world)
    if not expert.plan(veh.x, veh.y, veh.yaw, goal)[0]:
        return None
    net = None
    if policy_path:
        net = _net_cache.setdefault(policy_path, PolicyNet.load(policy_path))
    rnd = random.Random(777 * idx + ped_seed)
    lag = random.Random(idx).choice((0, 1, 2, 3)) if lag_mix else 0            # command delay in ticks (50 ms each)
    sense_every = 2 if lag else 1                                              # perception / lidar at 10 Hz when there is latency
    queue, sn = [(0.0, 0.0)] * lag, None
    obs = bev.ObsBuilder(world, bev.Noise(seed=idx * 7 + ped_seed))
    imgs, scs, ys = [], [], []
    cmd, tick, policy_steps, stuck = (0.0, 0.0), 0, 0, 0.0
    result = 'TIMEOUT'
    while sim.t < max_t:
        if sn is None or tick % sense_every == 0:
            sn = sim.sense()
        out = expert.update(sim.t, DT, veh.x, veh.y, veh.yaw, veh.v, sn['perception'], sn['points'], veh.w)
        if out['status'] in ('ARRIVED', 'BLOCKED'):
            result = out['status']
            break
        if tick % 2 == 0:                                         # policy step: 10 Hz
            img, sc = obs.build(expert.route, expert.k, veh.x, veh.y, veh.yaw, veh.v, veh.w, sim.t, 2 * DT,
                                sn['perception'], sn['points'])
            if policy_steps % 2 == 0:                             # record at 5 Hz
                imgs.append(img); scs.append(sc)
                ys.append((out['cmd_v'] / 9.0, max(-1.0, min(1.0, out['curv'] / 0.35))))
            policy_steps += 1
            if net is not None and rnd.random() >= beta:
                v_t, kappa = net.forward(img, sc)
                cmd = (v_t, max(abs(veh.v), min(v_t, 1.0)) * kappa)
            else:
                cmd = (out['cmd_v'], out['cmd_w'])
        applied = cmd
        if lag:
            queue.append(cmd)
            applied = queue.pop(0)
        sim.step(applied[0], applied[1], DT)
        tick += 1
        stuck = stuck + DT if (abs(veh.v) < 0.05 and out['cmd_v'] > 1.0) else 0.0
        if stuck > 25.0:                                         # the learner is wedged: stop this episode
            result = 'STUCK'
            break
    if not imgs:
        return None
    return {'idx': idx, 'imgs': np.stack(imgs), 'sc': np.stack(scs), 'y': np.array(ys, dtype=np.float32),
            'result': result, 'violations': dict(sim.rules.counts), 'time': sim.t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--routes', type=int, default=120)
    ap.add_argument('--first', type=int, default=0, help='first route index (use new ones each round)')
    ap.add_argument('--beta', type=float, default=1.0, help='probability the expert acts (1 = pure imitation data)')
    ap.add_argument('--policy', default=None)
    ap.add_argument('--max-t', type=float, default=150.0)
    ap.add_argument('--perturb', action='store_true', help='start each route off the lane centre and at an angle (recovery data)')
    ap.add_argument('--lag-mix', action='store_true', help='randomise command latency (0-150 ms) and sensor rate per route')
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    jobs = [(a.first + i, 1 + (a.first + i) % 5, a.beta, a.policy, a.max_t, a.lag_mix, a.perturb) for i in range(a.routes)]
    t0 = time.time()
    parts = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(rollout, jobs):
            if r:
                parts.append(r)
                print(f"route {r['idx']:4d} {r['result']:8s} {len(r['y']):4d} samples {r['time']:5.0f}s sim  violations "
                      f"{sum(r['violations'].values())}", flush=True)
    parts.sort(key=lambda r: r['idx'])
    np.save(a.out + '_imgs.npy', np.concatenate([p['imgs'] for p in parts]))
    np.save(a.out + '_sc.npy', np.concatenate([p['sc'] for p in parts]))
    np.save(a.out + '_y.npy', np.concatenate([p['y'] for p in parts]))
    np.save(a.out + '_ep.npy', np.concatenate([np.full(len(p['y']), p['idx']) for p in parts]))
    n = sum(len(p['y']) for p in parts)
    clean = sum(1 for p in parts if p['result'] == 'ARRIVED' and not sum(p['violations'].values()))
    print(f'wrote {n} samples from {len(parts)} routes ({clean} arrived clean) to {a.out}_*.npy in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
