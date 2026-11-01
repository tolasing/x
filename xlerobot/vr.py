"""XLeVR, XLeRobot's own VR input, run inside Isaac Sim from the pinned checkout.
Its WebXR page is served over HTTPS and the Quest streams controller poses back over a websocket."""

from __future__ import annotations

import asyncio
import functools
import http.server
import logging
import socket
import ssl
import subprocess
import sys
import threading
from pathlib import Path

from xlerobot.asset import ROBOT_DIR, XLEVR_DIR

CERT_DIR = ROBOT_DIR / "certs"
WEB_UI_DIR = XLEVR_DIR / "web-ui"
HTTPS_PORT = 8443
# Not configurable: web-ui/vr_app.js hardcodes wss://<host>:8442.
WEBSOCKET_PORT = 8442

logger = logging.getLogger(__name__)


def lan_ip() -> str:
    """The address a headset on the LAN reaches this machine at. The containers run on the host
    network, so this is the host's. A UDP connect sends nothing; it only picks the route."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def ensure_certificate(host_ip: str) -> tuple[Path, Path]:
    """A self-signed cert for this machine, made once. Upstream commits a cert.pem AND its
    key.pem, so that private key is public; it is never used here."""
    cert, key = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-sha256",
            "-days",
            "365",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-subj",
            "/CN=xlerobot-isaac-sim",
            "-addext",
            f"subjectAltName=IP:{host_ip},IP:127.0.0.1,DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    key.chmod(0o600)
    return cert, key


def _import_xlevr():
    """Import ``xlevr`` from the pinned checkout, without upstream's vr_monitor.py: that one
    hardcodes /home/vec/..., os.chdir()s the whole process, and loads certs relative to cwd."""
    if str(XLEVR_DIR) not in sys.path:
        sys.path.insert(0, str(XLEVR_DIR))
    from xlevr.config import XLeVRConfig
    from xlevr.inputs import vr_ws_server
    from xlevr.inputs.base import ControlGoal

    # vr_ws_server print()s the headset pose on every message, ~70 Hz. A module global shadows
    # the builtin for that module alone, so this quiets it without touching anyone else's stdout.
    vr_ws_server.print = lambda *args, **kwargs: logger.debug(" ".join(str(a) for a in args))
    return XLeVRConfig, vr_ws_server.VRWebSocketServer, ControlGoal


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args) -> None:
        pass


class XLeVRServer:
    """Upstream's websocket server and an HTTPS server for its web UI, on one daemon thread.
    ``goals()`` returns the latest ControlGoal per side without blocking the physics loop."""

    def __init__(self, https_port: int = HTTPS_PORT, host: str = "0.0.0.0") -> None:
        self.https_port = https_port
        self.host = host
        self.ip = lan_ip()
        self._goals: dict[str, object] = {"left": None, "right": None, "headset": None}
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._https: http.server.ThreadingHTTPServer | None = None
        self.ControlGoal = None

    @property
    def url(self) -> str:
        return f"https://{self.ip}:{self.https_port}"

    def start(self, timeout: float = 10.0) -> None:
        config_cls, server_cls, self.ControlGoal = _import_xlevr()
        cert, key = ensure_certificate(self.ip)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(cert), str(key))

        handler = functools.partial(_Quiet, directory=str(WEB_UI_DIR))
        self._https = http.server.ThreadingHTTPServer((self.host, self.https_port), handler)
        self._https.socket = context.wrap_socket(self._https.socket, server_side=True)
        threading.Thread(target=self._https.serve_forever, name="xlevr-https", daemon=True).start()

        config = config_cls(
            https_port=self.https_port,
            websocket_port=WEBSOCKET_PORT,
            host_ip=self.host,
            certfile=str(cert),
            keyfile=str(key),
        )
        threading.Thread(
            target=lambda: asyncio.run(self._serve(server_cls, config)), name="xlevr-wss", daemon=True
        ).start()
        if not self._ready.wait(timeout):
            raise RuntimeError(f"XLeVR's websocket server did not start within {timeout} s")
        if self._error is not None:
            raise RuntimeError(f"XLeVR's websocket server failed: {self._error}") from self._error

    async def _serve(self, server_cls, config) -> None:
        queue: asyncio.Queue = asyncio.Queue()
        server = server_cls(queue, config)
        try:
            await server.start()
            if not server.is_running:
                raise RuntimeError(f"could not bind wss://{config.host_ip}:{config.websocket_port}")
        except BaseException as error:  # handed to start(), which raises it on the caller's thread
            self._error = error
            self._ready.set()
            return
        self._ready.set()
        while True:
            goal = await queue.get()
            with self._lock:
                if goal.arm in self._goals:
                    self._goals[goal.arm] = goal

    def goals(self) -> dict[str, object]:
        with self._lock:
            return dict(self._goals)

    def stop(self) -> None:
        if self._https is not None:
            self._https.shutdown()
