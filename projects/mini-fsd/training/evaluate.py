"""Closed-loop evaluation: drive the same trips with the rules expert and/or the learned policy and compare.

    .venv/bin/python training/evaluate.py --mode both --goals 14 --seeds 2
Success = arrives with zero traffic-rule violations (the same bar scripts/stress.py holds the expert to).
"""
import argparse
import sys
from multiprocessing import Pool

import common
from mini_fsd.behavior import Driver
from mini_fsd.bev import Noise
from mini_fsd.closedloop import drive
from mini_fsd.learned import LearnedDriver, PolicyNet
from mini_fsd.sim_core import SimCore

_net = {}


def job(args):
    gi, seed, mode, weights, noisy, lag, comp = args
    world = common.world()
    sim = SimCore(world, seed=seed)
    if mode == 'expert':
        factory = Driver
    else:
        net = _net.setdefault(weights, PolicyNet.load(weights))
        factory = lambda w: LearnedDriver(w, net, Noise(seed=gi * 31 + seed) if noisy else None, latency_comp=comp)   # noqa: E731
    r = drive(sim, common.eval_goal(gi), max_t=240.0, driver_factory=factory,
              lag=lag, sense_every=2 if lag else 1)
    r = {k: v for k, v in r.items() if k != 'driver'}
    r.update(gi=gi, seed=seed, mode=mode, counts=dict(sim.rules.counts), events=list(sim.rules.events))
    return r


def summarize(rows, label):
    n = len(rows)
    arrived = sum(r['result'] == 'ARRIVED' for r in rows)
    clean = sum(r['result'] == 'ARRIVED' and not sum(r['counts'].values()) for r in rows)
    kinds = {}
    for r in rows:
        for k, v in r['counts'].items():
            kinds[k] = kinds.get(k, 0) + v
    times = [r['time'] for r in rows if r['result'] == 'ARRIVED']
    print(f'{label:8s} arrived {arrived}/{n}   clean (arrived, no violations) {clean}/{n}   '
          f'violations {({k: v for k, v in kinds.items() if v} or "none")}   mean trip {sum(times) / max(len(times), 1):.0f}s')
    return clean / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['expert', 'learned', 'both'], default='both')
    ap.add_argument('--weights', default=common.WEIGHTS)
    ap.add_argument('--goals', type=int, default=14)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--noise', action='store_true', help='feed the learned policy noisy perception')
    ap.add_argument('--lag', type=int, default=0, help='delay commands by N ticks (0.05 s each) and refresh sensors at 10 Hz, like ROS')
    ap.add_argument('--comp', type=float, default=0.0, help='latency compensation for the learned driver, seconds')
    ap.add_argument('--procs', type=int, default=7)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    modes = ['expert', 'learned'] if a.mode == 'both' else [a.mode]
    jobs = [(g, s, m, a.weights, a.noise, a.lag, a.comp) for m in modes for g in range(a.goals) for s in range(1, a.seeds + 1)]
    with Pool(a.procs) as pool:
        rows = list(pool.imap_unordered(job, jobs))
    for m in modes:
        mine = sorted((r for r in rows if r['mode'] == m), key=lambda r: (r['gi'], r['seed']))
        if a.verbose:
            for r in mine:
                bad = {k: v for k, v in r['counts'].items() if v}
                print(f"  {m:7s} goal#{r['gi']:2d} seed{r['seed']} {r['result']:8s} {r.get('time', 0):4.0f}s {bad or ''} "
                      f"{r.get('msg', '') if r['result'] != 'ARRIVED' else ''}")
                for e in r['events'][:3]:
                    print('          ', e['t'], e['text'])
        summarize(mine, m)


if __name__ == '__main__':
    main()
