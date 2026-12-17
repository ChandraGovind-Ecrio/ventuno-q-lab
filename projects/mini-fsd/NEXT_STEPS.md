# mini-fsd: where we stopped, and where to begin

Updated 2026-12-17. Design and measurements are in `README.md` (section "Learned driver") and `training/README.md`.

## State right now

- **Everything is built, trained and tested; nothing is running in the background.**
- Shipped learned model = **round 5** (`bricks/ros-sim/ros_ws/src/mini_fsd/weights/fsd_policy.npz` = `models/policy_r5.npz`, baked into the current `fsd-ros-sim:local`). Round 4 is kept as `models/policy_r4.npz`.
- Tests on this state: 38 unit, 17 end-to-end, 6/6 real-time learned trips, 5 link, numpy-vs-PyTorch, headless UI: all pass. Offline: rules driver 56/56, learned 56/56, chained trips 18/18.
- The `mini-fsd` app is **stopped**. The agent cannot start it (permission classifier); you start it. The work is **committed and pushed** (see `git log`).

## 1. Start the app and look at it (the only unverified part)

```bash
cd ~/VentunoProjects/ventuno-q-lab/projects/mini-fsd
./run.sh status        # nothing else running? (start stops any running app)
./run.sh start && ./run.sh logs
```
Open `http://<board-ip>:7000` (`hostname -I` on the board). Check: the city draws, signal lamps change, pedestrians appear at kerbs, `WASD` drives, a click sets an orange destination, `F` engages FSD and the header
explains what it is doing, violation counters tick when you run a red light, a drive key takes over, `Space` stops, and the **Rules / Learned model** buttons switch the driver
(try both on the same trip, and a second trip started from wherever the first stopped). Also check the LED matrix glyph / RGB colour about 30 s after boot.
Note anything that looks or feels wrong, then update "Not verified" in the README.

## 2. Housekeeping (optional)

`data/` (about 5.4 GB) and `models/` are gitignored; the 1.3 MB `weights/fsd_policy.npz` is committed. If you want the disk back: `rm -rf data` (datasets can be regenerated with `./run.sh train`, about 2 h);
`docker rmi node:22-alpine` (only used by `./run.sh uitest`; it is re-pulled when needed).

## 2b. Optional: teach the learned model the new map (about 45 min, mostly unattended)

On `district` the shipped model misses some stop lines at T-junctions (13/18 chained trips vs 18/18 for the rules driver). Fine-tune it on that layout without forgetting `grid`:
```bash
cd ~/VentunoProjects/ventuno-q-lab/projects/mini-fsd
export MINI_FSD_LAYOUT=district
nohup env PYTHONUNBUFFERED=1 .venv/bin/python training/collect.py --out data/round_6 --routes 80 --first 600 --beta 0.25 \
      --policy bricks/ros-sim/ros_ws/src/mini_fsd/weights/fsd_policy.npz --lag-mix --perturb > data/collect_r6.log 2>&1 &
# when it prints "wrote ... samples":
unset MINI_FSD_LAYOUT; .venv/bin/python training/train.py --tag r6 --epochs 4 --init models/policy_r5.pt --no-export
for L in district grid; do MINI_FSD_LAYOUT=$L .venv/bin/python training/chain.py --weights models/policy_r6.npz --seeds 3; done
```
Ship it only if `district` improves and `grid` stays clean (then copy `models/policy_r6.npz` to `weights/fsd_policy.npz`, rebuild the image, rerun the tests).

## 3. Ideas for later

A numbered, time-estimated list of things to add is in `ROADMAP.md` (road closures with rerouting, curved roads, what-the-AI-sees panel, race mode, safety net, 3D, ...). Pick by number.

## 4. Then: 3D

`training/README.md` ("Scaling to a 3D simulator") lists what a Gazebo world must provide (same topics, the semantic map generated from `world.py`, `/perception` from a camera + detector on the NPU)
and how `dataset_recorder` records new training data from topics alone. Cheap first step: a three.js 3D view of the existing city in the browser. Real step: Gazebo Harmonic headless replacing `sim_node`,
then record expert data there and fine-tune from the 2D model (`train.py --init`), then DAgger in 3D.

## Housekeeping notes

- Training environment: `MF_TRAIN=1 ./setup.sh` installs PyTorch (CPU) from `requirements-train.txt`. Never `pip install torch` without the CPU index (the default aarch64 wheel pulls about 9 GB of CUDA libraries). `source env.sh` first so pip uses the project cache.
- Never `pkill -f <pattern>` where the pattern is in your own command line (it kills the shell). Use `ps -eo pid,args | awk '/[d]agger\.py/ {print $1}' | xargs kill`.
- Ideas: an expert-vs-learned side-by-side in the UI, more DAgger rounds to remove the last missed stop lines under latency, a safety envelope around the learned policy, NPC cars.
