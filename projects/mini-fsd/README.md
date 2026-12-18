# mini-fsd 🚗

A proof-of-concept "mini FSD" on the Arduino VENTUNO Q. A simulated car drives around a small **ROS 2 (Jazzy)** city
with stop signs, traffic lights, crosswalks with pedestrians and a slow zone. You drive it from a browser, or click a
destination and engage **FSD**: it routes along the lanes and obeys the rules. Touch a drive key and you take over at once.
A rule checker judges both of you. FSD can be driven by a hand-written **rules driver** or by a **learned neural-network driver** trained
in simulation (switch in the UI); see "Learned driver" below. You can also **close streets**, before or during a trip, and
FSD finds another way; see "Road closures". There are two map layouts.

**Quick start** (details under "Setup" and "Run"):

```bash
cd projects/mini-fsd
./setup.sh                 # first time only
./run.sh start             # stops any other running App
# open http://<board-ip>:7000, click a road, press F
./run.sh stop
```

This folder is **both** a lab project (setup/teardown/run scripts, pinned requirements, tests) **and** an Arduino App
(`app.yaml`, `python/`, `sketch/`, `assets/`, `bricks/`). `python/` plays the role of `src/` because App Lab fixes
those folder names. `setup.sh` links the folder into `~/ArduinoApps/mini-fsd` so `arduino-app-cli` can start it.

> **Exception to the lab's "no Docker" rule (agreed with the owner):** ROS 2 is not installed on the board and
> cannot be apt-installed without sudo, so the ROS sim runs in a locally built image `fsd-ros-sim:local`
> (built from `ros:jazzy-ros-base`). Docker is already how the App framework runs apps. The image lives in
> Docker's storage, not in this folder; `teardown.sh` removes it.

## What it does

- **The world:** two-lane roads (right-hand traffic) with buildings in the blocks. The app is set to the irregular `district`
  layout; the regular `grid` layout (see "Map layouts") is ~112 x 72 m with 4 x 3 intersections, four of them with traffic lights
  (13 signal heads, pre-timed 10 s green / 3 s yellow / all-red gaps) and eight all-way stops. Every road leg has a zebra
  crossing. Slow zones are 16 km/h, other roads 29 km/h. There are no other cars.
- **Road closures:** close any block between two intersections and FSD reroutes.
- **Pedestrians:** at crosswalks (14 on `grid`), a person arrives at a kerb, waits 3 to 8 s, crosses, and leaves; later another arrives.
  Nobody appears next to a moving car.
- **The car:** 4.2 x 1.8 m, steering-limited (3.3 m minimum turning radius, cannot turn on the spot), accelerates at up to
  2.5 m/s^2 and brakes at up to 5 m/s^2, 180-degree forward lidar (30 m, 1 degree spacing).
- **Manual driving:** `W` accelerate (to 32 km/h), `S` brake then reverse, `A`/`D` steer (needs speed). Letting go brakes the car.
- **FSD:** click a road to set a destination, press `F`. It plans a route on the lane graph (Dijkstra), plans a speed profile
  (limits, curves, braking early), and handles:
  - **stop signs:** full stop at the line, 2 s dwell, then go;
  - **traffic lights:** it only knows a light's colour through its *perception* feed; red means stop, yellow gets one stop/go
    decision (stop if it can brake at 3 m/s^2, otherwise go) that it then sticks to, an unseen light is treated as red;
  - **pedestrians:** yields to anyone on the crosswalk or waiting at the kerb, stopping 1.3 m before the edge; slows on approach;
  - **anything else on its path** that the lidar sees: stops short of it; blocked for 20 s ends in `BLOCKED`.
  Its reasoning shows live ("waiting at red light", "yielding to pedestrian", next stops and distances).
- **Takeover:** any drive key during FSD returns to manual at once. `Space` stops in any mode.
- **Rule checker** (for FSD *and* manual): red lights, rolled stop signs (a stop only counts within 3 m of the line),
  failing to yield to a pedestrian in or beside your path, sustained speeding, leaving the road, collisions. Counters and the
  latest events show in the browser.
- **On the board:** the LED matrix shows a glyph for the mode (M, A, check, !, X) and RGB LED 1 changes colour.

| Mode | Meaning |
|---|---|
| `MANUAL` | keys drive the car |
| `FSD` | self-driving to the destination |
| `ARRIVED` | at the destination, stopped |
| `BLOCKED` | no route, destination not near a road, off the route, or blocked for 20 s |
| `STOPPED` | stop requested, until you act |

## How it works

```
Browser --WebSocket--> python/main.py --rosbridge ws :9090--> ros-sim container (fsd-ros-sim:local)
 (assets/)                |  Bridge.notify("set_mode")          sim_node        physics, collisions, lidar, signals, pedestrians, rules
                          v                                     perception_node what the car can "see": signal colours + people (camera stand-in)
                     sketch/sketch.ino (MCU)                    fsd_node        route + speed plan + behaviours + steering   (wraps behavior.Driver)
                                                                mode_mux        owns the mode and /cmd_vel, deadman, takeover
```

The logic lives in ROS-free modules in `bricks/ros-sim/ros_ws/src/mini_fsd/mini_fsd/`, so it is unit-testable and can be run
faster than real time; the ROS nodes are thin wrappers.

| Module | Role |
|---|---|
| `world.py` | the city: lane graph (nodes, straight and turning lanes), stop lines, signals, crosswalks, buildings, speed zones, routing, JSON for the UI. Deterministic. |
| `vehicle.py` | car model and lidar |
| `peds.py` | pedestrian simulation and `perceive()` (what the car sees: signal heads in a +-80 degree cone, people in a +-115 degree cone) |
| `rules.py` | the traffic-rule checker |
| `behavior.py` | `Driver`: route features, speed profile, stop sign / signal / crosswalk / lidar behaviours, pure-pursuit steering, rerouting around closures |
| `bev.py` | builds the bird's-eye observation the learned model looks at |
| `learned.py` | `LearnedDriver`: the trained network (plain numpy) with the same interface as `Driver` |
| `sim_core.py` | physics + collisions + rules, shared by `sim_node` and the offline tests |
| `gridmap.py` | occupancy grid, collision, raycast |
| `closedloop.py` | drives the `Driver` through `SimCore` offline |

ROS topics: `/cmd_vel /odom /scan /tf` (standard), `/world` (latched city JSON), `/sim/dynamic` (true signal states + people),
`/perception`, `/rules`, `/closures /closures/set`, `/teleop/cmd_vel /fsd/cmd_vel /fsd/goal /fsd/path /fsd/enable /fsd/status /fsd/behavior /fsd/driver /fsd/route /mode_request /mode`.
Static map knowledge (where stop lines and crosswalks are) comes from the world model, like an HD map; **dynamic** knowledge
(signal colours, pedestrians) only arrives through `/perception`. A camera + detector node would replace `perception_node`.

## Requirements

VENTUNO Q with Docker and `arduino-app-cli` (as shipped), internet for the first image build (~1 GB base image),
about 5 GB free disk. No sudo.

## Setup from a fresh clone

```bash
cd projects/mini-fsd
./setup.sh              # disk check, .venv (roslibpy), builds fsd-ros-sim:local, links the App into ~/ArduinoApps
```

## Run

Only one Arduino App runs at a time. **Starting mini-fsd stops whatever App is running.** Check first:

```bash
./run.sh status            # shows running apps and the sim container; "no apps" means nothing will be stopped
```

### Start

```bash
./run.sh start             # same as: arduino-app-cli app start ~/ArduinoApps/mini-fsd
```

The first start takes longer: the App framework prepares the Python container and installs `roslibpy` from
`python/requirements.txt` (needs internet), then starts the `ros-sim` container from the local image and the sketch
on the MCU. The image must have been built first (`./setup.sh`), because the brick never pulls it.

```bash
./run.sh logs              # follow Python logs; Ctrl-C only stops following, not the app
```

A healthy start shows `connected to rosbridge` from `mini-fsd`, and `./run.sh status` shows the app `running` with a
`sim container ... (healthy)` line. `MCU notify failed` early on means the sketch was not ready yet; it is harmless.

### Use it

1. Find the board's address: `hostname -I` on the board (use the LAN address, usually the first one).
2. In a browser on the same network open `http://<board-ip>:7000`.
3. The header shows `connected`, the mode badge `MANUAL`, and the city appears with the car at the left of the bottom road.
4. Drive with `W A S D` / arrows. Click a road to set a destination (orange cross), press `F`. Any drive key takes over, `M` for
   manual, `Space` to stop. The panel on the right shows speed, the speed limit, FSD's reasoning, your violation counters.
5. Press `C` and click a street on the route to close it; FSD reroutes (see "Road closures").
6. The LED matrix and RGB LED 1 show the mode, but the matrix stays dark until ~30 s after boot on purpose.

### Restart after changing something

| You changed | Do |
|---|---|
| `python/`, `assets/`, `sketch/`, `app.yaml` | `./run.sh restart` |
| anything under `bricks/ros-sim/` (ROS nodes, world, Dockerfile) | `bricks/ros-sim/build_image.sh`, then `./run.sh restart` |
| the map layout (`./run.sh layout NAME`) | `./run.sh restart` |
| sketch looks stale | `arduino-app-cli app clean-cache user:mini-fsd --force`, then `./run.sh restart` |

### Stop

```bash
./run.sh stop              # same as: arduino-app-cli app stop ~/ArduinoApps/mini-fsd
./run.sh status            # confirm: app stopped, no sim container listed
```

This stops the Python app, the sim container and the MCU sketch. It does not start another App afterwards, and
mini-fsd is not set as the boot default (`arduino-app-cli properties get default` shows what auto-runs). To get back to
a previous App, start it by path (`arduino-app-cli app list` shows what exists).
If a `ros-sim` container is somehow left running after a stop: `docker ps --filter ancestor=fsd-ros-sim:local`, then `docker rm -f <name>`.

`arduino-app-cli monitor` prints the sketch's serial output (`mode 0..4`) while the App runs.

## Remove everything

```bash
./run.sh stop
./teardown.sh --yes        # removes .venv, .cache, the Docker image and the ~/ArduinoApps link (--base also drops ros:jazzy-ros-base)
```

It refuses to run while a `fsd-ros-sim:local` container is running. Docker keeps its build cache, so teardown frees little
disk. For a true from-scratch rebuild: `MF_DOCKER_BUILD_ARGS=--no-cache ./setup.sh`.
Disk figures are in `docs/disk-mini-fsd-*.txt` at the repo root.

## Road closures

Close any block of street between two intersections, before a trip or in the middle of one, and FSD finds another way.

**In the browser:** press `C` (or **Close / open roads**), then click a street; click it again to reopen. Shift-click does the same without the mode. **Reopen all** clears them. A striped barrier and a red tint mark a closed street.

- FSD learns of a closure immediately, like a navigation alert (it does not need to see the barrier). If its route runs into the closed street it replans from where it is and says "rerouted: N m to go". Reopening a street makes it switch back only if that is clearly shorter.
- Stops already made at signs are remembered across a reroute. Works with both the rules driver and the learned driver.
- A closure is **refused** if the car is on that street, or too close to the junction at either end to react ("try again in a moment").
- `BLOCKED` with "the destination is on a closed road", or "no way there with these roads closed": the car cannot U-turn, so closures can box it in even when a human could get there.
- The barriers are solid: the lidar sees them, and driving into one by hand counts as a collision.

ROS: `/closures/set` (`std_msgs/String` JSON `{"id": "L10E", "closed": true}` or `{"reopen_all": true}`), `/closures` (latched JSON: closed ids, last message). Street ids are `L<i><j><E|N>`.

| Measured (2026-12-18) | Rules driver | Learned driver |
|---|---|---|
| Offline: 40 random trips per map with 53 streets closed mid-trip, `grid` (`./run.sh closures`) | 38 arrived clean, 2 correctly blocked, 0 bad | 38 / 2 / 0 (100 ms latency) |
| Same on `district` | 34 arrived clean, 6 correctly blocked, 0 bad | 33 / 6 / **1 bad** (rolled a T-junction stop sign, the known weakness below) |
| Real-time ROS (`./run.sh e2e-closures`), both maps | 10 / 10 on each | 10 / 10 on each |

## Map layouts

Two layouts ship, selected by `MINI_FSD_LAYOUT`. The app is set to `district` (in `bricks/ros-sim/brick_compose.yaml`);
the offline commands and tests use `grid` unless you set the variable. Roads are straight with 90-degree junctions in both; layouts differ in block sizes, which streets exist, and where signals, stop signs and slow zones are.

| Layout | What it is |
|---|---|
| `grid` | the original 4 x 3 regular city, 112 x 72 m (the layout the models were trained on) |
| `district` | 5 x 4 irregular city, 128 x 94 m: uneven blocks, **three streets removed** (so some junctions become T-junctions and routes need detours), six signalised junctions, four slow zones |

![the district layout](docs/layout_district.png)

```bash
./run.sh layout                 # show which layout the app uses
./run.sh layout district        # switch the app to it, then:
./run.sh restart                # (no image rebuild needed; it is an environment variable on the ros-sim container)
./run.sh preview                # re-render docs/layout_*.png
MINI_FSD_LAYOUT=district ./run.sh stress 10 3      # any offline command can run on another layout
```
Adding a layout means adding an entry to `LAYOUTS` in `world.py` (positions of the street lines, which links are removed, signal and zone sets); `tests/test_layouts.py` then checks it
(every lane reachable, no dead ends, drivable turns, removed streets solid, signals never conflict). Curved roads and other junction angles are not supported yet (that needs a different road engine).

Measured on `district`, with the models trained only on `grid` (no retraining):

| Test | Rules driver | Learned driver (shipped model) |
|---|---|---|
| 30 random trips offline (`./run.sh stress 10 3`) | **30 / 30 clean** | |
| 14 trips x 2 seeds, 100 ms latency + compensation | 28 / 28 clean | **26 / 28 clean** (1 red light, 1 rolled stop sign) |
| 6 chained trips x 3 seeds (`training/chain.py`) | 18 / 18 | **13 / 18**: all five failures are rolled stop signs, three of them at the same T-junction |
| 6 real-time ROS trips (`./run.sh e2e-learned`) | 6 / 6 | 6 / 6 |
| The original `grid` after the change | unit tests unchanged, 17 / 17 end-to-end | same |

So the learned driver carries over to a map it never saw, but it is weaker where a junction looks different from the four-way crossings it trained on (T-junctions where a street was removed).
That is a normal generalisation gap; fine-tuning on this layout is the fix (see `NEXT_STEPS.md`).

## Learned driver (a small neural network that drives)

A CNN looks at a 64 x 64 bird's-eye image around the car (road, route and its speed limit, stop lines, crosswalks, signal colours it can see,
pedestrians, lidar) plus five scalars, and outputs a target speed and a steering curvature. It was trained **only in simulation** by imitating the
rules driver, then improved with DAgger (the model drives, the rules driver corrects it, repeat). The trained network (1.3 MB) runs as plain numpy
inside the ROS container, so the image has no ML framework. Switch drivers with the **Rules / Learned model** buttons, or `ros2 topic pub /fsd/driver std_msgs/String "{data: learned}"`.
Everything about training, the observation contract and the path to a 3D simulator is in [`training/README.md`](training/README.md).

What the measurements show (same trips, same pedestrians, scored by the same rule checker; "clean" = arrives with zero violations). The shipped model is **round 5** of DAgger:

| Test | Result |
|---|---|
| Imitation only (round 0), offline | 6 of 14 trips clean: copying an expert alone is not enough |
| Shipped model, offline, 14 trips x 4 pedestrian seeds | **56 of 56 clean** (rules driver: 56 of 56), 50 s per trip vs 49 s |
| 100 ms latency (what ROS adds), no fix | 0 of 28 clean for the round-2 model: it brakes exactly where a zero-latency expert would and overshoots stop lines |
| Latency-randomised DAgger (rounds 3 to 4) | 14 of 28 clean |
| **plus latency compensation** (`latency_comp` = 0.1 s: the policy sees the pose it will have when its command lands) | round 5: **28 of 28** at 100 ms, 27 of 28 at 150 ms, 28 of 28 at 100 ms with noisy perception |
| Chained trips offline (`training/chain.py`: each trip starts where the last one stopped, often mid-turn and off the lane) | round 4: 15 of 18; **round 5 (perturbed-start DAgger): 18 of 18** (rules driver 12 of 12) |
| Real ROS, real time (`./run.sh e2e`) | 17 of 17 checks, including a learned-driver trip with no violations |
| Real ROS, six trips in a row (`./run.sh e2e-learned`) | round 4: 5 of 6 (trip 6 drifted off the road after a mid-turn start); **round 5: 6 of 6 clean** (one run, not a guarantee) |

How it got here, in order: imitation alone failed on its own mistakes, so DAgger rounds had the learner drive while the expert corrected it; ROS latency
broke the result, so later rounds randomise latency and the policy gets latency compensation; and trips that start from a bad pose (you stop, then pick a new destination) broke it
again, so a round starts the car off the lane centre and at an angle. Each failure was found by a test, then fixed with data or a small change, then re-tested.

Limits: it only knows this city (it generalises to new routes and pedestrian timing, not to new maps); it was trained for latencies up to about 150 ms and needs `latency_comp`
(a ROS parameter of `fsd_node`, default 0.1 s); it still uses the lane-graph route planner, so only speed and steering are learned; and it is a statistical copy of the rules driver,
so it can still miss a stop line occasionally (1 of 28 at 150 ms), which the rules driver does not.

## Tests

| Command | What it checks | Needs |
|---|---|---|
| `./run.sh closures [rules\|learned]` | close streets on the car's own route mid-trip, many times; every trip must arrive clean or be correctly blocked | image |
| `./run.sh e2e-closures [rules\|learned]` | 10 real-time ROS checks: refusal, closure mid-trip, reroute, arrival, reopen, closed destination | image |
| `./run.sh unit` | 53 tests (~1 min), including road closures, the observation builder, numpy network, learned driver and the layout checks: the world and lane graph (every lane reachable, turns drivable, signals never green both ways), vehicle limits, lidar, pedestrians, perception, every rule firing exactly once, and closed-loop drives (arrives with zero violations; holds at red then goes on green; waits at stop signs; rejects unreachable goals) | image |
| `./run.sh drive` | the offline closed loop on 3 routes, faster than real time | image |
| `./run.sh stress [GOALS] [SEEDS]` | random destinations x pedestrian seeds; every run must arrive with zero violations. `./run.sh stress 14 4` = 56 runs (~10 min on 6 cores). Re-run a few with `scripts/stress.py 14 4 3:2 7:3`; replay one with `scripts/trace.py GOAL SEED T0 T1` | image |
| `./run.sh e2e` | 17 checks on the real ROS nodes in real time (~5 min), including the dataset recorder and a learned-driver trip: topics, manual drive and braking, a rolled stop sign is counted, FSD refused without a goal, FSD arrives with no violations and explains itself, takeover, STOP, off-road destination ends in BLOCKED | image |
| `./run.sh e2e-learned [rules\|learned]` | six real-time ROS trips in a row with that driver, counting rule violations | image |
| `./run.sh link` | 5 tests of `python/ros_link.py` over rosbridge from the host venv | image + `.venv` |
| `./run.sh modeltest` | the exported numpy network gives the same answers as the PyTorch one | `.venv` with `MF_TRAIN=1 ./setup.sh` |
| `./run.sh uitest` | headless run of the web UI's JavaScript in a Node container (not a browser) | image + `node:22-alpine` |
| `./run.sh train` / `./run.sh evaluate` | train the learned driver / compare it with the rules driver in closed loop; `training/chain.py` is the chained-trip test | `.venv` with `MF_TRAIN=1 ./setup.sh` |

## Verified, and not

Verified on 2026-12-18, with road closures, on an image rebuilt with the Docker cache:
- 53 unit tests, 17 end-to-end checks, the headless UI test (including the closure clicks): all pass.
- `e2e-closures`: 10 of 10, both drivers, both maps. Offline closure stress: the table under "Road closures".
- 5 link tests pass when run alone. One failed once while six sim containers ran in parallel (the car moved 1.97 m where the test wants more than 2.0).
- `app start` on the board: the app runs, the page, its files and the live data channel answer on the LAN address, and the app connects to rosbridge.

Verified on 2026-12-17 or earlier, before road closures:
- Rules driver offline stress: **56 of 56** random drives arrive with zero violations (14 destinations x 4 pedestrian seeds).
- Learned driver (round 5): the numbers in the table above, and the numpy-vs-PyTorch equivalence test.
- The sketch compiles for the VENTUNO Q (`arduino-cli compile -b arduino:zephyr:ventunoq sketch`), unchanged since the first version.
- The sim container uses about 1 core of 8 (85 to 103%) and ~311 MB RAM while the rules driver drives (not re-measured with the learned driver).
- A from-scratch `--no-cache` image rebuild (2026-11-27, before the learned driver).

**Not verified:** how the current page looks and behaves in a browser (the road-closure controls and the Rules/Learned buttons in particular),
and the LED matrix / RGB output.

## Limits and simplifications

- No other cars, no lane changes, no turn signals; signals are pre-timed; pedestrians never jaywalk or run.
- Perception is ground truth within range and field of view, not a vision model. The lidar sees the front 180 degrees only.
- The kinematic car has no tyre slip or suspension.
- FSD yields to anyone waiting at a kerb, so it can wait up to about 15 s at a busy crosswalk.

## Troubleshooting

- **The page loads forever**, but `docker ps` shows the app up: the app's Docker network may have lost its address (seen once on this board; cause unknown).
  This prints an `inet` line when the network is fine: `ip -4 addr show "br-$(docker network inspect -f '{{.Id}}' mini-fsd_default | cut -c1-12)"`.
  If it does not, rebuild the network: `./run.sh stop && docker rm mini-fsd-main-1 mini-fsd-ros-sim-1 && docker network rm mini-fsd_default && ./run.sh start`.
- UI says "ROS not connected": check `docker image ls fsd-ros-sim` exists (run `./setup.sh`), and `./run.sh status`.
- `ros-sim` fails to start from the brick: the compose uses `pull_policy: never`, so the image must be built first.
- Stale sketch: `arduino-app-cli app clean-cache user:mini-fsd --force`, then `./run.sh start`.
- Matrix stays dark for ~30 s after boot on purpose (boot logo).
- Manual steering does nothing: a car cannot turn at a standstill; get some speed first.

## Later: 3D

3D is the next step and has not been started. Other ideas, with time estimates, are in [`ROADMAP.md`](ROADMAP.md); where to resume is in [`NEXT_STEPS.md`](NEXT_STEPS.md).
Two routes, pick when you get there:
1. **Cheap:** render the existing city in 3D in the browser (three.js chase camera). Buildings already carry heights (`world.buildings`).
2. **Real:** Gazebo Harmonic headless replacing `sim_node` on the same topics, with a rendered camera feeding an object detector on the
   VENTUNO Q's NPU through the `perception_node` slot instead of ground truth. Check Gazebo arm64 packages and headless sensor
   rendering on this GPU first.
