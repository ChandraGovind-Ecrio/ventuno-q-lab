# mini-fsd: things we can add later

Pick by number and ask for them. Times are my estimates of hands-on work (tests included); "unattended" means background training/evaluation you don't have to watch.
Everything below works on both layouts (`grid`, `district`) unless noted. Written 2026-12-17.

## Do first (you, about 10 minutes)
**0. Look at it.** `./run.sh layout district && ./run.sh restart`, open `http://<board-ip>:7000`, drive, click a destination, press `F`, try the Rules / Learned buttons, and check the LED matrix.
The app has never been seen in a browser by me, so anything that looks or feels wrong is worth more than any new feature.

## Things you would see in the demo
| # | What | Time | Notes |
|---|---|---|---|
| 1 | **Road closures and rerouting.** Click a street to close it (barrier appears), FSD reroutes mid-trip. Stage 1: click to close/open, FSD learns instantly, replans for both drivers. | 1.5 h | Edge cases (closure at the next junction, car stopped mid-junction, destination closed) decide the final time |
| 1b | Stage 2 of closures: closures that appear and clear by themselves, and the car only reacts when it can *see* the barrier; stress test over many random closures | +1 to 1.5 h | After 1 |
| 2 | **"What the AI sees" panel.** The bird's-eye picture the learned model looks at, plus its target speed and steering next to what the rules driver would do | 35 min | One new ROS topic and a UI panel |
| 3 | **Race mode: you vs FSD.** Pick a route, drive it yourself, then watch FSD drive it; scoreboard of time and rule violations | 40 min | |
| 4 | **Record and replay a drive** in the browser, with the rule violations marked on a timeline | 1.5 h | |
| 5 | **Jaywalkers and sprinting pedestrians** (people who cross away from crosswalks or step out suddenly) to test emergency braking | 1 h | The rules driver may need a new reaction; the learned driver would need data (see 10, 11) |
| 6 | **Other cars** (lead-car following, yielding at stop signs) | 6 to 8 h | Biggest: the model's input has no "vehicle" channel, so the observation format changes and the model must be retrained (about 3 h of that unattended) |

## Maps
| # | What | Time | Notes |
|---|---|---|---|
| 7 | **Curved roads and skewed junctions** by bending the grid. Stage A (about 1 h): curves drawn, rules driver driving on them, a picture to check. Stage B: measure the learned model | 2 h total | Roads keep the same connections; no roundabouts yet |
| 8 | **A full road engine**: roundabouts, Y-junctions, diagonal links, dead ends | +4 to 6 h after 7 | Only if 7 is still not intricate enough |
| 9 | **Random layout generator** for training and for proving "follows the rules whatever the map" on unseen maps | +1 h after 7 | Gives the model many maps to learn from |

## Model quality
| # | What | Time | Notes |
|---|---|---|---|
| 10 | **Fine-tune on `district`** so the learned driver stops missing stop lines at the T-junctions (now 13/18 chained trips vs 18/18 for the rules driver) | 45 min, unattended | Commands already in `NEXT_STEPS.md` |
| 11 | **More DAgger rounds** to remove the last missed stop lines under latency (150 ms: 27/28 clean) | about 40 min per round, unattended | Diminishing returns after one or two |
| 12 | **Emergency-brake safety net** around the learned driver: if the lidar sees something on its path closer than it can stop for, brake regardless of the network | 30 min | A rule layered on top; labelled in the UI |

## 3D and scale
| # | What | Time | Notes |
|---|---|---|---|
| 13 | **3D view in the browser** (three.js chase camera over the existing city; buildings already have heights) | 2 to 3 h | Needs the three.js file vendored into `assets/` (about 600 KB download) |
| 14 | **Real 3D: Gazebo + a camera + an object detector on the VENTUNO Q's NPU** feeding `/perception`; record data with `dataset_recorder`, fine-tune, DAgger in 3D | 1 to 2 days, uncertain | First step is checking Gazebo Harmonic works headless on this board; see `training/README.md` "Scaling to a 3D simulator" |

## Housekeeping
| # | What | Time | Notes |
|---|---|---|---|
| 15 | **Clean rebuild and benchmark row**: `teardown.sh --yes` + `MF_DOCKER_BUILD_ARGS=--no-cache ./setup.sh`, rerun every suite, add a CPU / RAM / latency row to `results/benchmarks.csv` through `common/harness.py` | 40 min | Lab convention; last from-scratch rebuild was 2026-11-27, before the learned driver |

## Suggested picks by time available
- **30 to 40 min:** 2 (what the AI sees), 12 (safety net) or 3 (race mode).
- **About 1.5 h:** 1 (road closures, stage 1): the strongest "it improvises" demo for the cost.
- **About 2 h:** 7 (curves), in stages so you see a picture after the first hour.
- **While you do something else:** 10 and 11 run unattended.
- **Longer-term direction:** 13, then 14.

## State to know about
`brick_compose.yaml` in your working copy says `district` (committed default is `grid`). The five earlier commits and the layout commit are on origin. Round-5 model is shipped.
