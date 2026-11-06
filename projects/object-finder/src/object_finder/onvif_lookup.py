"""Optional helper: ask an ONVIF camera for its RTSP stream URI (onvif-zeep)."""
from __future__ import annotations

import os
from pathlib import Path


def _wsdl_dir() -> str:
    # onvif-zeep installs its WSDL files next to the package, not inside it.
    import onvif
    here = Path(onvif.__file__).resolve().parent
    for cand in (here / "wsdl", here.parent / "wsdl", here.parents[3] / "wsdl"):
        if (cand / "devicemgmt.wsdl").exists():
            return str(cand)
    raise FileNotFoundError("onvif-zeep WSDL directory not found")


def get_stream_uris(host: str, port: int, user: str, password: str) -> list[dict]:
    """Return [{'profile', 'token', 'width', 'height', 'uri'}] for every media profile.

    The returned URIs normally do NOT contain credentials; combine with
    config.with_credentials() before opening.
    """
    from onvif import ONVIFCamera

    cam = ONVIFCamera(host, port, user, password, _wsdl_dir())
    media = cam.create_media_service()
    out = []
    for prof in media.GetProfiles():
        req = media.create_type("GetStreamUri")
        req.ProfileToken = prof.token
        req.StreamSetup = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
        uri = media.GetStreamUri(req).Uri
        res = getattr(getattr(prof, "VideoEncoderConfiguration", None), "Resolution", None)
        out.append({"profile": prof.Name, "token": prof.token,
                    "width": getattr(res, "Width", None), "height": getattr(res, "Height", None),
                    "uri": uri})
    return out


def write_env_url(env_file: Path, url: str) -> None:
    """Set CAMERA_RTSP_URL in .env (keeps other lines; file mode 600)."""
    lines = env_file.read_text().splitlines() if env_file.exists() else []
    lines = [l for l in lines if not l.startswith("CAMERA_RTSP_URL=")]
    lines.insert(0, f"CAMERA_RTSP_URL={url}")
    env_file.write_text("\n".join(lines) + "\n")
    os.chmod(env_file, 0o600)
