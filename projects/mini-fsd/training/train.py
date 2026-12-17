"""Train the policy on everything in data/round_*_*.npy (simulated collection) and data/ros_*_*.npy (recorded from ROS topics). Warm-starts from --init (used between DAgger rounds).

    .venv/bin/python training/train.py --tag r0 --epochs 20
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import common
from model import PolicyNet, export


def load_data():
    names = sorted(p[:-len('_y.npy')] for pat in ('round_*_y.npy', 'ros_*_y.npy') for p in glob.glob(os.path.join(common.DATA, pat)))
    parts = [(np.load(n + '_imgs.npy'), np.load(n + '_sc.npy'), np.load(n + '_y.npy'), np.load(n + '_ep.npy')) for n in names]
    return [np.concatenate(x) for x in zip(*parts)], names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--init', default=None)
    ap.add_argument('--max-samples', type=int, default=150_000)
    ap.add_argument('--no-export', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    torch.manual_seed(0)
    (imgs, sc, y, ep), names = load_data()
    if len(y) > a.max_samples:                                  # keep the newest data if there is too much
        sl = slice(len(y) - a.max_samples, None)
        imgs, sc, y, ep = imgs[sl], sc[sl], y[sl], ep[sl]
    val = (ep % 10 == 0)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    print(f'{len(y)} samples from {len(names)} rounds ({len(tr_idx)} train / {len(va_idx)} validation, split by route)', flush=True)
    imgs_t, sc_t, y_t = torch.from_numpy(imgs), torch.from_numpy(sc), torch.from_numpy(y)
    net = PolicyNet().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr_idx) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)

    def weights(yb):                                            # stopping and cornering matter most
        return 1.0 + 1.0 * (yb[:, 0] < 0.12).float() + 1.5 * (yb[:, 1].abs() > 0.3).float()

    def evaluate():
        net.eval(); tot_v = tot_k = agree = 0.0
        with torch.no_grad():
            for i in range(0, len(va_idx), 512):
                b = va_idx[i:i + 512]
                p = net(imgs_t[b], sc_t[b])
                tot_v += (p[:, 0] - y_t[b, 0]).abs().sum().item() * 9.0
                tot_k += (p[:, 1] - y_t[b, 1]).abs().sum().item() * 0.35
                agree += ((p[:, 0] * 9 < 0.5) == (y_t[b, 0] * 9 < 0.5)).sum().item()
        n = max(len(va_idx), 1)
        return tot_v / n, tot_k / n, agree / n

    t0 = time.time()
    for epoch in range(a.epochs):
        net.train()
        perm = np.random.permutation(tr_idx)
        run = 0.0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            p = net(imgs_t[b].contiguous(memory_format=torch.channels_last), sc_t[b])
            lv = F.smooth_l1_loss(p[:, 0], y_t[b, 0], reduction='none', beta=0.05)
            lk = F.smooth_l1_loss(p[:, 1], y_t[b, 1], reduction='none', beta=0.1)
            loss = ((lv + 0.5 * lk) * weights(y_t[b])).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += loss.item() * len(b)
        mv, mk, ag = evaluate()
        print(f'epoch {epoch + 1:2d}/{a.epochs}  train loss {run / len(perm):.4f}   val: speed MAE {mv:.2f} m/s, '
              f'curvature MAE {mk:.3f} 1/m, stop/go agreement {ag * 100:.1f}%   ({time.time() - t0:.0f}s)', flush=True)
    os.makedirs(common.MODELS, exist_ok=True)
    path = os.path.join(common.MODELS, f'policy_{a.tag}.pt')
    torch.save(net.state_dict(), path)
    export(net, os.path.join(common.MODELS, f'policy_{a.tag}.npz'))
    if not a.no_export:
        os.makedirs(os.path.dirname(common.WEIGHTS), exist_ok=True)
        export(net, common.WEIGHTS)
    print('saved', path, '' if a.no_export else '(exported to ' + common.WEIGHTS + ')')


if __name__ == '__main__':
    main()
