"""Load camera settings from .env and mask credentials for logging."""
import os
import re
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from .paths import ENV_FILE


def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Minimal KEY=VALUE parser (no dependency). Real env vars take precedence."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items() if k.startswith("CAMERA_")})
    return values


_SECRET_PARAMS = r"(?:password|passwd|pass|pwd|token|auth|key|secret)"


def mask_url(url: str) -> str:
    """Mask credentials for logging, both forms cameras use:
    rtsp://user:secret@host/x       -> rtsp://user:***@host/x
    rtsp://host/x?password=secret   -> rtsp://host/x?password=***
    """
    url = re.sub(rf"([?&;]{_SECRET_PARAMS}=)[^&;#]*", r"\1***", url, flags=re.I)
    try:
        parts = urlsplit(url)
        if parts.password is None:
            return url
        netloc = parts.netloc.rsplit("@", 1)[1]
        user = parts.username or ""
        return urlunsplit(parts._replace(netloc=f"{user}:***@{netloc}"))
    except ValueError:
        return re.sub(r"//([^:/@]*):[^@]*@", r"//\1:***@", url)


def with_credentials(uri: str, user: str, password: str) -> str:
    """Insert URL-encoded credentials into an RTSP URI."""
    p = urlsplit(uri)
    host = p.netloc.rsplit("@", 1)[-1]
    return urlunsplit(p._replace(netloc=f"{quote(user, safe='')}:{quote(password, safe='')}@{host}"))


def rtsp_url(env: dict[str, str] | None = None) -> str:
    env = env if env is not None else load_env()
    url = env.get("CAMERA_RTSP_URL", "")
    if not url:
        raise SystemExit("CAMERA_RTSP_URL is not set. Copy .env.example to .env "
                         "(or run `./run.sh lookup-uri --write-env`).")
    return url
