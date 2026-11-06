# YOLO11n vs YOLO-World-s on 6 snapshots

Snapshots: `projects/object-finder/data/snapshots/raw`; imgsz 640; no ground truth (agreement only).
COCO has `cup` but not `mug`, `tv` but not `monitor`: YOLO11n gets the COCO names; YOLO-World is run with the user's words (mug/monitor, mapped to cup/tv for scoring) and with the COCO words.

## conf >= 0.1

| class | yolo11n boxes (imgs) | world(user words) boxes (imgs) | world(COCO words) boxes (imgs) | yolo11n max score | world(user words) max score | world(COCO words) max score | YOLO11n boxes matched by world(user) IoU>=.5 |
|---|---|---|---|---|---|---|---|
| cup | 0 (0) | 0 (0) | 0 (0) | - | 0.07 | - | 0/0 |
| chair | 11 (6) | 6 (6) | 6 (6) | 0.51 | 0.83 | 0.83 | 11/11 |
| laptop | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |
| tv | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |
| keyboard | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |

## conf >= 0.25

| class | yolo11n boxes (imgs) | world(user words) boxes (imgs) | world(COCO words) boxes (imgs) | yolo11n max score | world(user words) max score | world(COCO words) max score | YOLO11n boxes matched by world(user) IoU>=.5 |
|---|---|---|---|---|---|---|---|
| cup | 0 (0) | 0 (0) | 0 (0) | - | 0.07 | - | 0/0 |
| chair | 8 (6) | 6 (6) | 6 (6) | 0.51 | 0.83 | 0.83 | 8/8 |
| laptop | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |
| tv | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |
| keyboard | 0 (0) | 0 (0) | 0 (0) | - | - | - | 0/0 |

## Mean detect() latency on snapshots (ms)

- yolo11n: 67.9
- world(user words): 220.7
- world(COCO words): 220.0

Side-by-side images: `projects/object-finder/data/compare` (local only, not committed).
