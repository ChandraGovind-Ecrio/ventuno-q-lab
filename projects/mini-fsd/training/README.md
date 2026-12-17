# Training the learned driver

A small CNN learns to drive by **imitating the rules-based driver** (`behavior.Driver`) in simulation, then improves with
**DAgger**. Nothing here needs a robot or a camera. Training uses the project venv (PyTorch, CPU build); the trained
network runs in the ROS container as plain numpy (`mini_fsd/learned.py`), so the ROS image has no ML framework.

## What the model sees and outputs

Observation = a 64 x 64 bird's-eye image (0.5 m cells; 22 m ahead of the car, 10 m behind, +-16 m to the sides, rotated so the car
faces up) with 10 channels, plus 5 scalars. Defined once in `mini_fsd/bev.py` (`SPEC`) and **stored inside the model file**; a
model trained for a different spec is refused at load time.

| Channel | Content | Source |
|---|---|---|
| road, stop_sign, crosswalk | the semantic map layer around the car | world model ("HD map") |
| route | the planned route ahead, pixel value = speed limit | route planner |
| sig_red / yellow / green / unknown | signal stop lines coloured by what the car currently sees | `/perception` (remembered for 1 s) |
| ped | pedestrians, remembered 1.5 s and extrapolated | `/perception` |
| lidar | lidar returns | `/scan` |

Scalars: speed, time at rest (cap 3 s), distance driven since a full 2 s stop (so it knows it already stopped at this sign), distance to
the route end, yaw rate. Output: **target speed** and **steering curvature**. The car then turns them into commands exactly as the
rules driver does, so the physics, mode switching, takeover and rule checker are shared.

Training adds perception noise (pedestrian misses and jitter, signal misses, sparse lidar) so the model is not tuned to perfect input.

## Pipeline

```
collect.py   expert (beta=1) or learner+expert mix (DAgger) drives random trips; records (observation, expert label) at 5 Hz  -> data/round_N_*.npy
train.py     trains on everything so far (warm start between rounds), exports the numpy model                                 -> models/, ros_ws/.../weights/fsd_policy.npz
evaluate.py  closed-loop: rules driver vs learned policy on the same trips; success = arrives with zero rule violations
dagger.py    runs collect -> train -> evaluate for several rounds
```

```bash
./run.sh train --rounds 3 --routes 100 --epochs 12 --epochs-later 5     # ~1 h on this board
./run.sh evaluate --mode both --goals 14 --seeds 2 [--noise]             # compare with the rules driver
./run.sh modeltest                                                       # numpy export == PyTorch
```

Recipe that produced the shipped model (all with `--lag-mix`/`--perturb` where noted; routes per round 80 to 100):
round 0 expert only; rounds 1 to 2 learner mixed with expert (beta 0.5, 0.25); rounds 3 to 4 the same with **randomised latency** (`--lag-mix`: 0 to 150 ms command delay, sensors at 10 Hz);
round 5 **perturbed start poses** (`--perturb`: the car starts off the lane centre and at an angle). Evaluate under ROS-like conditions with `evaluate.py --lag 2 --comp 0.1`
and with `chain.py`; train a candidate with `train.py --tag rN --init models/policy_r(N-1).pt --no-export` and only copy it into `weights/` once it beats the shipped model.

DAgger in one line: the learner drives, the expert (shadowing it at every step) says what it would have done, and those corrections are
added to the dataset, so the model learns to recover from its own mistakes instead of only seeing perfect driving.

Datasets are large (about 1 GB per 25k samples) and live in `data/` (gitignored). The small exported model
(`ros_ws/src/mini_fsd/weights/fsd_policy.npz`, ~1.3 MB) is committed and shipped in the ROS image.

## Scaling to a 3D simulator (Gazebo + a camera)

The model's whole interface to the world is the observation spec above, built from standard ROS data, so moving to 3D does not mean
retraining from scratch:

| Needed in 3D | How |
|---|---|
| Same topics | `/odom`, `/scan`, `/cmd_vel`, `/tf` from Gazebo (`ros_gz_bridge`) in place of `sim_node` |
| Same semantic map | generate the 3D world from `world.py` (roads, lanes, stop lines, signals, crosswalks, buildings with heights) so the map layer is identical |
| `/perception` from a camera | a camera + detector node (an object detector on the VENTUNO Q NPU) publishes the same message: signal colours and pedestrian positions. Replaces `perception_node`; the training noise already mimics its misses and jitter |
| New training data | run the rules driver in 3D with `ros2 run mini_fsd dataset_recorder -p out_dir:=...`; it rebuilds the observation and the label from topics only (`/fsd/route`, `/fsd/behavior`), writing `ros_N_*.npy` that `train.py` picks up automatically |
| Fine-tune | `./run.sh train` warm-starts from the 2D model: train on a mix of 2D and 3D data, then DAgger in 3D |

If the 3D version needs more than this (for example raw camera pixels as an extra input), add an image encoder next to the BEV encoder and bump
`SPEC['version']`; old models then refuse to load instead of silently misbehaving.
