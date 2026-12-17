"""Chained-trip regression test, like using the app: drive one trip after another from wherever the car stopped.

    .venv/bin/python training/chain.py [--driver learned|rules] [--seeds 3] [--lag 2] [--comp 0.1]
The car often stops mid-turn or slightly off the lane; the next trip must recover from that pose. Training trips all start
aligned with a lane, so this catches models that cannot.
"""
import argparse

import common
from mini_fsd.behavior import Driver
from mini_fsd.closedloop import drive
from mini_fsd.learned import LearnedDriver, PolicyNet
from mini_fsd.sim_core import SimCore

from mini_fsd import world as world_mod

# the grid layout uses the fixed trips shared with scripts/learned_trips.py; other layouts use six reproducible random lane points
GOALS = ([(86.0, 10.25), (20.0, 58.0), (70.0, 30.0), (30.0, 40.0), (94.0, 58.0), (40.0, 14.0)] if world_mod.LAYOUT == 'grid'
         else [common.eval_goal(g) for g in range(6)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--driver', choices=['learned', 'rules'], default='learned')
    ap.add_argument('--weights', default=common.WEIGHTS)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--lag', type=int, default=2)
    ap.add_argument('--comp', type=float, default=0.1)
    a = ap.parse_args()
    w = common.world()
    net = PolicyNet.load(a.weights) if a.driver == 'learned' else None
    factory = (lambda wd: LearnedDriver(wd, net, latency_comp=a.comp)) if net else Driver
    clean = total = 0
    notes = []
    for seed in range(1, a.seeds + 1):
        sim = SimCore(w, seed=seed)
        row = []
        for i, g in enumerate(GOALS):
            before = sum(sim.rules.counts.values())
            r = drive(sim, g, max_t=200, driver_factory=factory, lag=a.lag, sense_every=2 if a.lag else 1)
            ok = r['result'] == 'ARRIVED' and sum(sim.rules.counts.values()) == before
            clean += ok; total += 1
            if not ok and r['result'] == 'ARRIVED':
                notes.append(f"seed {seed} trip {i + 1}: {sim.rules.events[-1]['text']} at t={sim.rules.events[-1]['t']}")
            row.append(f"{i + 1}:{'ok' if ok else r['result'][:3] if r['result'] != 'ARRIVED' else 'viol'}")
            for _ in range(60):
                sim.step(0.0, 0.0, 0.05)                      # settle 3 s, like the ROS script
        print(f'seed {seed}: ' + ' '.join(row), flush=True)
    for n in notes:
        print('   ', n)
    print(f'{a.driver} chained trips clean: {clean}/{total}  (lag {a.lag}, comp {a.comp})')


if __name__ == '__main__':
    main()
