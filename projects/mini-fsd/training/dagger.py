"""Imitation learning with DAgger: expert-only data first, then rounds where the learner drives and the expert labels.

    .venv/bin/python training/dagger.py --rounds 3 --routes 120 --epochs 15
Each round: collect -> train on everything so far (warm start) -> evaluate the learner. Prints a summary table.
"""
import argparse
import os
import subprocess
import sys
import time

import common

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def run(*cmd):
    print('>', ' '.join(os.path.basename(c) if c.startswith('/') else c for c in cmd), flush=True)
    subprocess.run([PY, *cmd], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=3, help='DAgger rounds after the expert-only round')
    ap.add_argument('--routes', type=int, default=120)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--epochs-later', type=int, default=10)
    ap.add_argument('--eval-goals', type=int, default=14)
    ap.add_argument('--eval-seeds', type=int, default=1)
    ap.add_argument('--procs', type=int, default=7)
    ap.add_argument('--start-round', type=int, default=0, help='continue an existing run from this round (data/round_N must not exist yet)')
    ap.add_argument('--betas', default=None, help='comma list of expert probabilities per round, e.g. 0.25,0.0')
    ap.add_argument('--stride', type=int, default=100, help='route-index block per round (keeps routes distinct across rounds)')
    ap.add_argument('--lag-mix', action='store_true', help='collect with randomised latency; also evaluate with --eval-lag')
    ap.add_argument('--eval-lag', type=int, default=0)
    ap.add_argument('--eval-comp', type=float, default=0.0)
    ap.add_argument('--perturb', action='store_true', help='collect with perturbed start poses (recovery data)')
    a = ap.parse_args()
    os.makedirs(common.DATA, exist_ok=True)
    betas = [1.0] + [max(0.0, 0.5 - 0.25 * i) for i in range(a.rounds)]       # 1.0, 0.5, 0.25, 0.0, ...
    if a.betas:
        betas = [float(b) for b in a.betas.split(',')]
    rounds = list(enumerate(betas, start=a.start_round)) if a.betas else list(enumerate(betas))
    t0 = time.time()
    for r, beta in rounds:
        out = os.path.join(common.DATA, f'round_{r}')
        cmd = [os.path.join(HERE, 'collect.py'), '--out', out, '--routes', str(a.routes), '--first', str(r * a.stride),
               '--beta', str(beta), '--procs', str(a.procs)]
        if r > 0:
            cmd += ['--policy', common.WEIGHTS]
        if a.lag_mix:
            cmd += ['--lag-mix']
        if a.perturb:
            cmd += ['--perturb']
        run(*cmd)
        train = [os.path.join(HERE, 'train.py'), '--tag', f'r{r}', '--epochs', str(a.epochs if r == 0 else a.epochs_later)]
        if r > 0:
            train += ['--init', os.path.join(common.MODELS, f'policy_r{r - 1}.pt')]
        run(*train)
        run(os.path.join(HERE, 'evaluate.py'), '--mode', 'learned', '--goals', str(a.eval_goals), '--seeds', str(a.eval_seeds),
            '--procs', str(a.procs), '--lag', str(a.eval_lag), '--comp', str(a.eval_comp))
        print(f'=== round {r} done (beta {beta}), {time.time() - t0:.0f}s elapsed ===', flush=True)


if __name__ == '__main__':
    main()
