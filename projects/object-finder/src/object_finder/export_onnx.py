"""Setup-time export of the downloaded .pt weights to ONNX (run by setup.sh).

* yolo11n.pt            -> models/yolo11n.onnx            (dynamic H/W)
* yolov8s-worldv2.pt    -> models/yolov8s-worldv2-q16.onnx (inputs: images +
  txt_feats[1,16,512]). Text embeddings are an INPUT, so any <=16 queries work
  at runtime without re-exporting; unused slots are zero and masked out.

    python -m object_finder.export_onnx [--force]
"""
from __future__ import annotations

import argparse
import logging

from . import paths

log = logging.getLogger(__name__)
OPSET = 17
WORLD_SLOTS = 16
YOLO11_ONNX = paths.MODELS_DIR / "yolo11n.onnx"
WORLD_ONNX = paths.MODELS_DIR / f"yolov8s-worldv2-q{WORLD_SLOTS}.onnx"


def _prepare(net, dynamic=True):
    net = net.fuse() if hasattr(net, "fuse") else net
    net.eval()
    for m in net.modules():
        if hasattr(m, "export") and hasattr(m, "format"):    # Detect / WorldDetect heads
            m.export, m.format, m.dynamic = True, "onnx", dynamic
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def export_yolo11(force=False):
    if YOLO11_ONNX.exists() and not force:
        return YOLO11_ONNX
    import torch
    from ultralytics import YOLO
    net = _prepare(YOLO(str(paths.MODELS_DIR / "yolo11n.pt")).model)
    im = torch.zeros(1, 3, 384, 640)
    tmp = YOLO11_ONNX.with_suffix(".tmp.onnx")
    torch.onnx.export(net, im, str(tmp), opset_version=OPSET, input_names=["images"],
                      output_names=["output0"], dynamo=False,
                      dynamic_axes={"images": {2: "height", 3: "width"}, "output0": {2: "anchors"}})
    _simplify(tmp)
    tmp.replace(YOLO11_ONNX)
    log.info("exported %s", YOLO11_ONNX)
    return YOLO11_ONNX


def export_world(force=False):
    if WORLD_ONNX.exists() and not force:
        return WORLD_ONNX
    import torch
    from ultralytics import YOLOWorld
    yw = YOLOWorld(str(paths.MODELS_DIR / "yolov8s-worldv2.pt"))
    net = yw.model
    # Size the head for WORLD_SLOTS classes without loading CLIP.
    net.txt_feats = torch.zeros(1, WORLD_SLOTS, 512)
    net.model[-1].nc = WORLD_SLOTS
    net.names = {i: f"q{i}" for i in range(WORLD_SLOTS)}
    net = _prepare(net)

    class WithText(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, images, txt_feats):
            return self.m.predict(images, txt_feats=txt_feats)

    im, txt = torch.zeros(1, 3, 384, 640), torch.zeros(1, WORLD_SLOTS, 512)
    tmp = WORLD_ONNX.with_suffix(".tmp.onnx")
    torch.onnx.export(WithText(net), (im, txt), str(tmp), opset_version=OPSET,
                      input_names=["images", "txt_feats"], output_names=["output0"], dynamo=False,
                      dynamic_axes={"images": {2: "height", 3: "width"}, "output0": {2: "anchors"}})
    _simplify(tmp)
    tmp.replace(WORLD_ONNX)
    log.info("exported %s", WORLD_ONNX)
    return WORLD_ONNX


def _simplify(path):
    import onnx
    import onnxslim
    model = onnxslim.slim(onnx.load(str(path)))
    onnx.save(model, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[export] %(message)s")
    for f in (export_yolo11(a.force), export_world(a.force)):
        print(f"[export] {f.name}: {f.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
