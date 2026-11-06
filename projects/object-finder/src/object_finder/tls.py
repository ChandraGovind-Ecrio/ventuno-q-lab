"""Self-signed HTTPS certificate for the web app (browsers only allow the microphone on
https:// pages or on localhost). Generated with the system `openssl` into the project's
.cache/tls/ (private key mode 600) and regenerated when the board's addresses change.
Your browser will warn once because the certificate is not from a public authority."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
from pathlib import Path

from . import paths

TLS_DIR = paths.CACHE_DIR / "tls"
DAYS = 825


def local_addresses() -> list[str]:
    ips: list[str] = []
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout
        ips = [a for a in out.split() if a.count(".") == 3]          # IPv4 only
    except Exception:
        pass
    if not ips:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("192.0.2.1", 9))
                ips = [s.getsockname()[0]]
        except OSError:
            pass
    return ips


def available() -> bool:
    return shutil.which("openssl") is not None


def ensure_cert() -> tuple[Path, Path, list[str]]:
    """-> (cert, key, addresses it covers). Creates or refreshes the certificate as needed."""
    host = socket.gethostname()
    ips = sorted(set(local_addresses() + ["127.0.0.1"]))
    sans = [f"IP:{ip}" for ip in ips] + ["DNS:localhost", f"DNS:{host}", f"DNS:{host}.local"]
    TLS_DIR.mkdir(parents=True, exist_ok=True)
    cert, key, stamp = TLS_DIR / "cert.pem", TLS_DIR / "key.pem", TLS_DIR / "sans.txt"
    want = ",".join(sans)
    if cert.exists() and key.exists() and stamp.exists() and stamp.read_text() == want:
        return cert, key, ips
    old = os.umask(0o077)                                            # key readable by us only
    try:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", str(DAYS),
             "-keyout", str(key), "-out", str(cert), "-subj", f"/CN={host}",
             "-addext", f"subjectAltName={want}"],
            check=True, capture_output=True, timeout=60)
    finally:
        os.umask(old)
    os.chmod(key, 0o600)
    stamp.write_text(want)
    return cert, key, ips
