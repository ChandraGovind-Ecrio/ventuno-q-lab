"""Command line entry points (stages 1-4). Run via ../../run.sh <command> --help."""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

from . import paths
from .config import load_env, mask_url, rtsp_url

log = logging.getLogger("object_finder")
DEFAULT_QUERIES = ["mug", "chair", "laptop", "monitor", "keyboard"]
COCO_COMPARE = ["cup", "chair", "laptop", "tv", "keyboard"]   # COCO names of the same objects
MODEL_LABELS = {"yolo11n": "YOLO11n (COCO baseline)", "yolo-world": "YOLO-World-s",
                "yolo11n-torch": "YOLO11n (COCO baseline, PyTorch ref)",
                "yolo-world-torch": "YOLO-World-s (PyTorch ref)"}


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _open_capture(timeout: float = 20.0):
    from .capture import LatestFrameCapture
    cap = LatestFrameCapture(rtsp_url()).start()
    log.info("opening %s", cap.safe_url)
    try:
        cap.wait_for_frame(timeout)
    except TimeoutError:
        cap.stop()
        raise
    return cap


# -- stage 1 ---------------------------------------------------------------
def cmd_snapshot(a):
    import cv2
    cap = _open_capture()
    try:
        time.sleep(a.measure)                      # let the FPS window fill
        f = cap.latest()
        out = Path(a.out) / f"snapshot-{_stamp()}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), f.image)
        s = cap.stats()
        print(f"stream      : {s['url']}")
        print(f"resolution  : {s['width']}x{s['height']}")
        print(f"FPS         : reported {s['reported_fps']}, measured {s['capture_fps']} "
              f"over last {cap._fps_window_s:.0f}s")
        print(f"frame age   : {s['frame_age_ms']} ms (since decode on this host)")
        print(f"frames/reconnects: {s['frames']}/{s['reconnects']}")
        print(f"saved       : {out}")
    finally:
        cap.stop()


def cmd_lookup_uri(a):
    from .config import with_credentials
    from .onvif_lookup import get_stream_uris, write_env_url
    env = load_env()
    host = a.host or env.get("CAMERA_HOST")
    user, pw = env.get("CAMERA_USER", ""), env.get("CAMERA_PASSWORD", "")
    if not host or not user:
        raise SystemExit("set CAMERA_HOST / CAMERA_USER / CAMERA_PASSWORD in .env")
    port = int(a.port or env.get("CAMERA_ONVIF_PORT", 80))
    profiles = get_stream_uris(host, port, user, pw)
    for i, p in enumerate(profiles):
        print(f"[{i}] {p['profile']:<20} {p['width']}x{p['height']}  {mask_url(p['uri'])}")
    if a.write_env is not None:
        url = with_credentials(profiles[a.write_env]["uri"], user, pw)
        write_env_url(paths.ENV_FILE, url)
        print(f"wrote CAMERA_RTSP_URL={mask_url(url)} to {paths.ENV_FILE}")


# -- stage 2/3 ---------------------------------------------------------------
def cmd_detect(a):
    import cv2
    from .annotate import draw
    from .detectors import make_detector
    det = make_detector(a.detector, conf=a.conf, imgsz=a.imgsz)
    cap = _open_capture()
    raw_dir = paths.DATA_DIR / "snapshots" / "raw"
    ann_dir = paths.DATA_DIR / "annotated" / det.name
    raw_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    try:
        seq = -1
        for i in range(a.count):
            f = cap.wait_for_frame(10, newer_than=seq)
            seq = f.seq
            t0 = time.perf_counter()
            dets = det.detect(f.image, a.queries)
            ms = (time.perf_counter() - t0) * 1000
            name = f"{_stamp()}-{i:02d}.jpg"
            if not a.no_save_raw:
                cv2.imwrite(str(raw_dir / name), f.image)
            cv2.imwrite(str(ann_dir / name), draw(f.image, dets, f"{det.name} {ms:.0f} ms"))
            found = ", ".join(f"{l} {s:.2f}" for l, s in zip(dets.labels, dets.scores)) or "-"
            print(f"[{i}] {ms:6.1f} ms  {found}")
            if i + 1 < a.count:
                time.sleep(a.interval)
    finally:
        cap.stop()
    print(f"raw -> {raw_dir}\nannotated -> {ann_dir}")


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _matched(ref, other, thr=0.5):
    """Number of `ref` boxes that have a same-label box in `other` with IoU >= thr."""
    return sum(any(lo == lr and _iou(br, bo) >= thr for bo, lo in zip(other.boxes, other.labels))
               for br, lr in zip(ref.boxes, ref.labels))


def cmd_compare(a):
    """YOLO11n vs YOLO-World on the same saved snapshots, COCO-covered classes only.

    No ground truth exists for these frames, so this reports counts, scores and
    cross-model agreement - not accuracy. Inspect the side-by-side images.
    """
    import cv2
    import numpy as np
    from .annotate import draw
    from .detectors import make_detector
    imgs = sorted(Path(a.raw_dir).glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no snapshots in {a.raw_dir}; run `detect` first")
    out_dir = paths.DATA_DIR / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Run everything at a low threshold, apply thresholds afterwards.
    yolo = make_detector("yolo11n", conf=0.05, imgsz=a.imgsz)
    world = make_detector("yolo-world", conf=0.05, imgsz=a.imgsz)
    to_coco = {"mug": "cup", "monitor": "tv"}
    configs = {
        "yolo11n": (yolo, COCO_COMPARE, {}),
        "world(user words)": (world, DEFAULT_QUERIES, to_coco),
        "world(COCO words)": (world, COCO_COMPARE, {}),
    }
    raw: dict[str, list] = {k: [] for k in configs}
    lat: dict[str, list] = {k: [] for k in configs}
    for img_path in imgs:
        img = cv2.imread(str(img_path))
        panels = []
        for key, (det, queries, remap) in configs.items():
            det.detect(img, queries)                  # (re)encode queries outside timing
            t0 = time.perf_counter()
            d = det.detect(img, queries)
            lat[key].append((time.perf_counter() - t0) * 1000)
            d.labels = [remap.get(l, l) for l in d.labels]
            raw[key].append(d)
            panels.append(draw(img, d.filter(a.thr), f"{key} conf>={a.thr}"))
        h = panels[0].shape[0] // 2
        small = [cv2.resize(p, (p.shape[1] * h // p.shape[0], h)) for p in panels]
        cv2.imwrite(str(out_dir / f"{img_path.stem}-compare.jpg"), np.vstack(small))

    lines = [f"# YOLO11n vs YOLO-World-s on {len(imgs)} snapshots",
             "", f"Snapshots: `{a.raw_dir}`; imgsz {a.imgsz}; no ground truth (agreement only).",
             "COCO has `cup` but not `mug`, `tv` but not `monitor`: YOLO11n gets the COCO names; "
             "YOLO-World is run with the user's words (mug/monitor, mapped to cup/tv for scoring) "
             "and with the COCO words.", ""]
    for thr in sorted({a.thr, 0.1, 0.25}):
        lines += [f"## conf >= {thr}", "",
                  "| class | " + " | ".join(f"{k} boxes (imgs)" for k in configs) + " | " +
                  " | ".join(f"{k} max score" for k in configs) + " | YOLO11n boxes matched by world(user) IoU>=.5 |",
                  "|" + "---|" * (2 * len(configs) + 2)]
        for cls in COCO_COMPARE:
            cells, scores, f = [], [], {}
            for key in configs:
                ds = [d.filter(thr, {cls}) for d in raw[key]]
                f[key] = ds
                cells.append(f"{sum(len(d) for d in ds)} ({sum(len(d) > 0 for d in ds)})")
                allsc = [s for d in raw[key] for s, l in zip(d.scores, d.labels) if l == cls]
                scores.append(f"{max(allsc):.2f}" if allsc else "-")
            n_ref = sum(len(d) for d in f["yolo11n"])
            m = sum(_matched(r, o) for r, o in zip(f["yolo11n"], f["world(user words)"]))
            lines.append(f"| {cls} | " + " | ".join(cells) + " | " + " | ".join(scores) +
                         f" | {m}/{n_ref} |")
        lines.append("")
    lines += ["## Mean detect() latency on snapshots (ms)", ""] + \
             [f"- {k}: {sum(v) / len(v):.1f}" for k, v in lat.items()] + \
             ["", f"Side-by-side images: `{out_dir}` (local only, not committed)."]
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report)
    (out_dir / "detections.json").write_text(json.dumps(
        {k: {p.name: d.to_list() for p, d in zip(imgs, v)} for k, v in raw.items()}, indent=1))
    if a.results_md:
        Path(a.results_md).write_text(report)
    print(report)


# -- stage 4 -----------------------------------------------------------------
def cmd_benchmark(a):
    from common.harness import (ResourceMonitor, append_csv_row, build_row, code_size_kb,
                                file_size_mb, run_benchmark)
    mon = ResourceMonitor(interval_s=0.2).start()   # before torch import: peak covers load
    cap = _open_capture()
    try:
        # Capture-only CPU so the decode cost inside "Avg CPU %" is visible.
        mon.mark_start()
        time.sleep(a.capture_baseline)
        cap_cpu = mon.mark_stop()
        cap_fps = cap.fps
        from .detectors import make_detector
        det = make_detector(a.detector, conf=a.conf, imgsz=a.imgsz)
        first = cap.latest()
        W, H = first.image.shape[1], first.image.shape[0]
        st = {"seq": -1, "unique": 0, "max_age": 0.0}

        def get_input():
            f = cap.latest()
            if f.seq != st["seq"]:
                st["seq"], st["unique"] = f.seq, st["unique"] + 1
            st["max_age"] = max(st["max_age"], f.age_s)
            return f

        reconnects0 = cap.reconnects
        print(f"benchmark {det.name}: warmup {a.warmup}, timed {a.duration:.0f}s, "
              f"stream {W}x{H}, queries {a.queries}", flush=True)
        res = run_benchmark(lambda f: det.detect(f.image, a.queries), get_input,
                            warmup=a.warmup, duration_s=a.duration, monitor=mon)
        stream_fps = cap.fps
        reconnects = cap.reconnects - reconnects0
    finally:
        cap.stop()
        mon.stop()
    print(res.summary())

    # Operations per inference: separate profiling pass AFTER the timed run (peak RAM already read).
    gops, ops_note = None, "GOPs n/a"
    try:
        from .detectors import make_detector
        counter = det if hasattr(det, "count_ops") else make_detector(
            a.detector.removesuffix("-torch"), conf=a.conf, imgsz=a.imgsz)
        oc = counter.count_ops(first.image, a.queries)
        gops = oc.gops
        ops_note = (f"GOPs = 2xMACs of Conv/MatMul executed for one frame, counted with the ORT profiler"
                    f"{'' if counter is det else ' on the ONNX twin of this network'}"
                    f"{'; uncounted ' + str(dict(oc.uncounted)) if oc.uncounted else ''}")
    except Exception as e:
        log.warning("op counting failed: %s", e)
        ops_note = f"GOPs n/a ({type(e).__name__})"

    r = a.imgsz / max(W, H)
    in_w, in_h = (math.ceil(W * r / 32) * 32, math.ceil(H * r / 32) * 32)
    weights = det.weight_files
    wnote = " + ".join(f"{p.name} {file_size_mb(p):.1f} MB" for p in weights)
    notes = (f"{det.precision}; imgsz {a.imgsz} (letterboxed to {in_w}x{in_h}); stream {W}x{H} "
             f"@ {stream_fps:.1f} fps; {res.n} timed frames ({st['unique']} distinct incl. warmup); "
             f"p50/p95 {res.percentile_ms(50):.0f}/{res.percentile_ms(95):.0f} ms; conf {a.conf}; "
             f"{det.runtime}; queries {'/'.join(a.queries)}; "
             f"CPU incl. RTSP decode (capture alone {cap_cpu:.0f}% @ {cap_fps:.1f} fps); "
             f"weights {wnote}; {ops_note}; NPU not used (CPU only)")
    if reconnects:
        notes += f"; WARNING {reconnects} reconnects, max frame age {st['max_age']:.1f}s"
    if a.detector == "yolo-world":
        notes += ("; CLIP text encoder loaded (in peak RAM)" if det.clip_loaded else
                  "; query embeddings from disk cache, CLIP not loaded (needed only for new words)")
    elif a.detector == "yolo-world-torch":
        notes += "; peak RAM includes CLIP text-encoder load for set_classes"
    row = build_row("Object finder: detector", a.label or MODEL_LABELS[a.detector], "CPU",
                    code_size_kb(paths.SRC_DIR), file_size_mb(*weights), res.peak_rss_mb,
                    res.avg_cpu_percent, res.avg_latency_ms, fps_cv=res.fps, gops=gops,
                    npu_util=0.0, notes=notes)
    if a.dry_run:
        print("dry run, not writing CSV:", json.dumps(row, indent=1))
        return
    append_csv_row(a.csv, row)
    print(f"appended row to {a.csv}:\n{json.dumps(row, indent=1)}")


# -- stage 5: speech-to-text benchmark -----------------------------------------
def cmd_benchmark_stt(a):
    from common.harness import (ResourceMonitor, append_csv_row, build_row, code_size_kb,
                                file_size_mb, run_benchmark)
    from .stt import MoonshineSTT, load_audio_file
    mon = ResourceMonitor(interval_s=0.2).start()          # started before the model loads
    audio = load_audio_file(a.wav, a.seconds or None)
    secs = len(audio) / 16000
    stt = MoonshineSTT(a.model, a.precision, a.threads)
    stats = {"tokens": 0, "enc": 0.0, "dec": 0.0, "n": 0, "text": ""}

    def step(_):
        return stt.transcribe(audio)

    def on_result(_x, r, _dt):
        stats["tokens"] += r.tokens
        stats["enc"] += r.encoder_ms
        stats["dec"] += r.decoder_ms
        stats["n"] += 1
        stats["text"] = r.text

    print(f"benchmark {stt.name}: warmup {a.warmup}, timed {a.duration:.0f}s, clip {Path(a.wav).name} "
          f"{secs:.1f}s, {a.threads} threads", flush=True)
    res = run_benchmark(step, lambda: None, warmup=a.warmup, duration_s=a.duration, monitor=mon,
                        on_result=on_result)
    mon.stop()
    print(res.summary())
    print(f"last transcript: {stats['text']!r}")

    gops, ops_note = None, "GOPs n/a"
    try:
        oc, r1 = stt.count_ops(audio)
        gops = oc.gops
        ops_note = (f"GOPs = 2xMACs of Conv/MatMul executed for one {secs:.1f}s clip (encoder + {r1.tokens} "
                    f"decoder steps), counted with the ORT profiler"
                    f"{'; uncounted ' + str(dict(oc.uncounted)) if oc.uncounted else ''}")
    except Exception as e:
        log.warning("op counting failed: %s", e)
        ops_note = f"GOPs n/a ({type(e).__name__})"

    n = max(stats["n"], 1)
    tok_s = stats["tokens"] / (sum(res.latencies_ms) / 1000.0) if res.latencies_ms else None
    weights = stt.weight_files
    kind = "int8 dynamic-quantised" if a.precision == "quantized" else "fp32"
    notes = (f"{kind}; {stt.runtime}; clip {Path(a.wav).name} trimmed to {secs:.1f}s "
             f"(not a 'find' command; real speech); {res.n} timed transcriptions back-to-back; "
             f"p50/p95 {res.percentile_ms(50):.0f}/{res.percentile_ms(95):.0f} ms; "
             f"real-time factor {res.avg_latency_ms / 1000 / secs:.2f}; "
             f"encoder/decoder {stats['enc'] / n:.0f}/{stats['dec'] / n:.0f} ms; "
             f"{stats['tokens'] / n:.1f} tokens/run, Tokens/s = decoder tokens / total transcription time "
             f"(speech decoder, not an LLM); transcript {stats['text']!r}; {ops_note}; "
             f"NPU not used (CPU only); no CV frames so FPS n/a")
    row = build_row("Object finder: speech-to-text", a.label or stt.name, "CPU",
                    code_size_kb(paths.SRC_DIR), file_size_mb(*weights), res.peak_rss_mb,
                    res.avg_cpu_percent, res.avg_latency_ms, fps_cv=None, tokens_s=tok_s, gops=gops,
                    npu_util=0.0, notes=notes)
    if a.dry_run:
        print("dry run, not writing CSV:", json.dumps(row, indent=1))
        return
    append_csv_row(a.csv, row)
    print(f"appended row to {a.csv}:\n{json.dumps(row, indent=1)}")


# -- emergency stop ------------------------------------------------------------
def cmd_ptz_stop(a):
    """Tell the camera to stop moving (e.g. after a server was killed mid-pan)."""
    from .ptz import from_env
    ptz = from_env(load_env())
    if ptz is None:
        raise SystemExit("set CAMERA_HOST / CAMERA_USER / CAMERA_PASSWORD in .env")
    t0 = time.time()
    while not ptz.connected and time.time() - t0 < 20:
        time.sleep(0.2)
    if not ptz.connected:
        raise SystemExit(f"could not reach the camera: {ptz.error or 'timed out'}")
    for _ in range(3):
        ptz.stop()
        time.sleep(0.7)
    ptz.close()
    print("sent Stop to the camera")


# -- web app -----------------------------------------------------------------
def cmd_serve(a):
    import socket
    from .web import FinderApp, serve
    cap = _open_capture()
    ptz = None
    if not a.no_ptz:
        from .ptz import from_env
        ptz = from_env(load_env())
        if ptz is None:
            log.warning("PTZ disabled: set CAMERA_HOST/CAMERA_USER/CAMERA_PASSWORD in .env")
    stt = None
    if not a.no_stt:
        from .stt import SttService
        stt = SttService(a.stt_model, a.stt_precision, a.stt_threads,
                         paths.DATA_DIR / "audio" if a.save_audio else None)
    app = FinderApp(cap, a.detector, a.conf, a.imgsz, a.queries, ptz=ptz, stt=stt).start()
    tls_files, scheme = None, "http"
    if not a.no_https:
        from . import tls
        if tls.available():
            cert, key, _ips = tls.ensure_cert()
            tls_files, scheme = (cert, key), "https"
        else:
            log.warning("openssl not found: serving plain HTTP, so the browser will block the microphone "
                        "(except at http://localhost via an SSH tunnel)")
    ip = "localhost"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("192.0.2.1", 9))
            ip = sk.getsockname()[0]
    except OSError:
        pass
    print(f"object finder: {scheme}://{ip}:{a.port}/   (Ctrl+C to stop)", flush=True)
    if scheme == "https":
        print("  Your browser will warn that the certificate is self-signed (it is made on this board): "
              "choose Advanced > Proceed once. HTTPS is what lets the microphone work.", flush=True)
    if a.host != "127.0.0.1":
        print("WARNING: no login - anyone on this network can view AND MOVE the camera. "
              "Use --host 127.0.0.1 with an SSH tunnel to keep it private.", flush=True)
    import signal

    def _graceful(signum, _frame):        # kill / closing the SSH session / Ctrl+C must all stop the camera
        raise KeyboardInterrupt
    # SIGINT too: a shell starts background jobs (nohup ./run.sh &) with SIGINT ignored, so the default
    # Ctrl+C / kill -INT would otherwise do nothing.
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, _graceful)
    try:
        serve(app, a.host, a.port, tls_files)
    except KeyboardInterrupt:
        print("shutting down: stopping search and camera...", flush=True)
    finally:
        app.stop()
        if ptz:
            ptz.close()          # sends Stop if the camera is mid-move
        cap.stop()


def main(argv=None):
    p = argparse.ArgumentParser(prog="object_finder", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="stage 1: save one frame, print resolution/FPS/age")
    s.add_argument("--out", default=str(paths.DATA_DIR / "snapshots"))
    s.add_argument("--measure", type=float, default=4.0, help="seconds to measure FPS")
    s.set_defaults(fn=cmd_snapshot)

    s = sub.add_parser("lookup-uri", help="optional: get RTSP URI(s) via ONVIF")
    s.add_argument("--host")
    s.add_argument("--port")
    s.add_argument("--write-env", type=int, metavar="PROFILE_INDEX",
                   help="store that profile's URI (with credentials) in .env")
    s.set_defaults(fn=cmd_lookup_uri)

    def det_args(s, default_conf=0.25):
        from .detectors import DETECTORS
        s.add_argument("--detector", choices=sorted(DETECTORS), default="yolo11n")
        s.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
        s.add_argument("--conf", type=float, default=default_conf)
        s.add_argument("--imgsz", type=int, default=640)

    s = sub.add_parser("detect", help="stages 2/3: detect on live frames, save raw + annotated")
    det_args(s)
    s.add_argument("--count", type=int, default=5)
    s.add_argument("--interval", type=float, default=2.0)
    s.add_argument("--no-save-raw", action="store_true")
    s.set_defaults(fn=cmd_detect)

    s = sub.add_parser("compare", help="stage 3: YOLO11n vs YOLO-World on saved snapshots")
    s.add_argument("--raw-dir", default=str(paths.DATA_DIR / "snapshots" / "raw"))
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--thr", type=float, default=0.25)
    s.add_argument("--results-md", default=str(paths.REPO_ROOT / "results" / "object-finder-compare.md"),
                   help="also write the (image-free) report here; '' to skip")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("benchmark", help="stage 4: warmup + timed run on live stream -> CSV row")
    det_args(s)
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--duration", type=float, default=60.0)
    s.add_argument("--capture-baseline", type=float, default=5.0,
                   help="seconds of capture-only CPU measurement before loading the model")
    s.add_argument("--label", help="override 'Main model(s)'")
    s.add_argument("--csv", default=str(paths.RESULTS_CSV))
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("benchmark-stt", help="speech-to-text: warmup + timed run -> CSV row")
    s.add_argument("--model", choices=["tiny", "base"], default="tiny")
    s.add_argument("--precision", choices=["float", "quantized"], default="float")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--wav", default=str(paths.MODELS_DIR / "samples" / "jfk.flac"),
                   help="speech clip (wav/flac/...; default: public-domain JFK sample)")
    s.add_argument("--seconds", type=float, default=3.0,
                   help="trim the clip to this many seconds (a voice command is short); 0 = whole clip")
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--duration", type=float, default=60.0)
    s.add_argument("--label", help="override 'Main model(s)'")
    s.add_argument("--csv", default=str(paths.RESULTS_CSV))
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_benchmark_stt)

    s = sub.add_parser("ptz-stop", help="emergency: tell the camera to stop moving")
    s.set_defaults(fn=cmd_ptz_stop)

    s = sub.add_parser("serve", help="web app: live annotated view + 'find the <object>'")
    s.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = whole LAN (default), 127.0.0.1 = this board only")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--detector", choices=["yolo-world", "yolo11n"], default="yolo-world")
    s.add_argument("--queries", nargs="+", default=["mug", "chair", "laptop"])
    s.add_argument("--conf", type=float, default=0.25)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--no-ptz", action="store_true", help="view only; never send PTZ commands")
    s.add_argument("--no-https", action="store_true",
                   help="plain HTTP (the browser then blocks the microphone except at http://localhost)")
    s.add_argument("--no-stt", action="store_true", help="disable the microphone / speech-to-text")
    s.add_argument("--stt-model", choices=["tiny", "base"], default="base")
    s.add_argument("--stt-precision", choices=["float", "quantized"], default="quantized")
    s.add_argument("--stt-threads", type=int, default=4)
    s.add_argument("--save-audio", action="store_true",
                   help="keep each recording as data/audio/voice-*.wav (off by default: your voice is not stored)")
    s.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    try:
        a.fn(a)
    except TimeoutError as e:
        raise SystemExit(f"error: {e}")
