"""Offline closed loop: the Driver drives the SimCore faster than real time (no ROS). Used by tests and scripts."""
from mini_fsd.behavior import Driver


def drive(sim, goal, max_t=300.0, dt=0.05, verbose=False, driver_factory=Driver, lag=0, sense_every=1, on_tick=None):
    """Plan to `goal` and drive until ARRIVED / BLOCKED / timeout. Returns a result dict.

    `driver_factory(world)` makes the driver: the rules-based `Driver` (default) or a `LearnedDriver`.
    `lag` delays every command by that many ticks and `sense_every` refreshes perception/lidar only every n-th tick, to
    mimic the latency of a real ROS pipeline. `on_tick(sim, driver)` runs every step (used to close roads mid-trip).
    """
    d = driver_factory(sim.world)
    v = sim.veh
    ok, msg = d.plan(v.x, v.y, v.yaw, goal)
    if not ok:
        return {'result': 'PLAN_FAILED', 'msg': msg}
    t0, last = sim.t, ''
    out = {'text': ''}
    queue = [(0.0, 0.0)] * lag
    sn, tick = None, 0
    while sim.t - t0 < max_t:
        if sn is None or tick % sense_every == 0:
            sn = sim.sense()
        tick += 1
        if on_tick:
            on_tick(sim, d)
            if d.route is None:
                return {'result': 'BLOCKED', 'msg': 'no way through after a closure', 'time': sim.t - t0, 'route_m': 0.0, 'driver': d}
        out = d.update(sim.t, dt, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'], v.w)
        if verbose and out['text'] != last:
            print(f"  t={sim.t - t0:6.1f}s  v={v.v:4.1f}  {out['status']:8s} {out['text']}")
            last = out['text']
        if out['status'] in ('ARRIVED', 'BLOCKED'):
            return {'result': out['status'], 'msg': out['text'], 'time': sim.t - t0, 'route_m': d.route.length,
                    'driver': d}
        cmd = (out['cmd_v'], out['cmd_w'])
        if lag:
            queue.append(cmd)
            cmd = queue.pop(0)
        sim.step(cmd[0], cmd[1], dt)
    return {'result': 'TIMEOUT', 'time': sim.t - t0, 'route_m': d.route.length, 'msg': out['text'], 'driver': d}
