"""
Perception Bridge — lightweight UDP subscriber for human-detection data.

Data flow:
  Perception host (Jetson Xavier NX)
      └─ ROS detection node subscribes to RealSense + runs YOLOv8
      └─ Publishes JSON detection datagrams over UDP to the laptop
  Laptop (this module)
      └─ Listens on PERCEPTION_BRIDGE_PORT
      └─ Maintains a rolling buffer of {angle_offset_deg, depth_m, confidence, timestamp}
      └─ On spin callback, snapshots "first human seen" → (angle, depth)

Protocol (one JSON object per UDP datagram):
  {"t": 1731234567.89, "angle": -12.3, "depth": 2.1, "conf": 0.87}

  angle   = center-of-bbox offset from image center in degrees (negative = left, positive = right)
  depth   = median depth inside the bbox in meters (or -1 if no depth)
  conf    = YOLO confidence 0..1

If the perception host is not reachable (default when laptop is only on the robot Wi-Fi),
the bridge silently returns empty results. No hard error — the caller handles "no humans".
"""

import json
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)

# Laptop-side port the perception host sends detections to.
# Must match the UDP port hardcoded in detection_node.py (the Jetson side).
# We bind 0.0.0.0 — perception host sends from whatever interface IP it has.
PERCEPTION_BRIDGE_PORT = 43898

# Keep detections for 30 seconds before tossing
MAX_AGE_SEC = 30.0


@dataclass
class HumanDetection:
    """One human detection snapshot."""
    angle_deg: float          # ±~35°, negative = left of image center
    depth_m: float            # meters, -1.0 if unknown
    confidence: float         # 0..1
    timestamp: float          # time.time() on laptop


class PerceptionBridge:
    """UDP listener + rolling buffer of human detections.

    Usage:
        bridge = PerceptionBridge()
        bridge.start()           # launches listener thread

        # While robot spins, take snapshots:
        snapshot = bridge.snapshot_best()   # highest-confidence recent detection
        snapshot = bridge.snapshot_first_since(t_0)  # first human seen after time t_0

        bridge.stop()
    """

    def __init__(self, port: int = PERCEPTION_BRIDGE_PORT):
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        # Keyed by detection timestamp (server t). Holds HumanDetection objects.
        self._buffer: deque = deque()
        self._lock = threading.Lock()
        self._first_detection_since: Optional[float] = None
        self._first_detection: Optional[HumanDetection] = None

    # -----------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------

    def start(self):
        """Bind UDP socket and start listener thread. Non-blocking."""
        if self._thread is not None:
            return
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        try:
            self._sock.bind(("0.0.0.0", self.port))
        except OSError as e:
            logger.warning(f"PerceptionBridge: cannot bind :{self.port} ({e}). "
                           "Detection will be unavailable.")
            self._sock = None
            return
        self._sock.settimeout(1.0)
        self._running = True
        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()
        logger.info(f"PerceptionBridge listening on :{self.port}")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._sock:
            try: self._sock.close()
            except Exception: pass
            self._sock = None

    # -----------------------------------------------------------
    # Ingest
    # -----------------------------------------------------------

    def _recv_loop(self):
        while self._running:
            if self._sock is None:
                break
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            det = HumanDetection(
                angle_deg=float(msg.get("angle", 0.0)),
                depth_m=float(msg.get("depth", -1.0)),
                confidence=float(msg.get("conf", 0.0)),
                timestamp=time.time(),
            )
            with self._lock:
                # Prune old entries
                cutoff = time.time() - MAX_AGE_SEC
                while self._buffer and self._buffer[0].timestamp < cutoff:
                    self._buffer.popleft()
                self._buffer.append(det)
                # Track first detection after a reset point
                if (self._first_detection_since is not None
                        and det.timestamp >= self._first_detection_since
                        and self._first_detection is None):
                    self._first_detection = det

    # -----------------------------------------------------------
    # Query API
    # -----------------------------------------------------------

    def reset_first_detection(self):
        """Call this BEFORE starting a spin. Marks t0 for 'first human seen'."""
        with self._lock:
            self._first_detection_since = time.time()
            self._first_detection = None

    def get_first_detection(self) -> Optional[HumanDetection]:
        """First human detected after last reset_first_detection()."""
        with self._lock:
            return self._first_detection

    def snapshot_best(self, min_confidence: float = 0.4) -> Optional[HumanDetection]:
        """Highest-confidence detection seen in the last 5 seconds."""
        cutoff = time.time() - 5.0
        with self._lock:
            best = None
            for d in reversed(self._buffer):   # newest first
                if d.timestamp < cutoff:
                    break
                if d.confidence >= min_confidence:
                    if best is None or d.confidence > best.confidence:
                        best = d
            return best

    def available(self) -> bool:
        """True if we are bound and receiving UDP packets."""
        with self._lock:
            return self._sock is not None

    def debug_dump(self) -> List[HumanDetection]:
        with self._lock:
            return list(self._buffer)


# ============================================================
# Quick self-test (does not need a perception host)
# ============================================================
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    port = int(sys.argv[1]) if len(sys.argv) > 1 else PERCEPTION_BRIDGE_PORT
    bridge = PerceptionBridge(port=port)
    bridge.start()

    print(f"Listening on UDP :{port}. Simulate packets with:")
    print(f"  echo '{{\"angle\": -12.3, \"depth\": 2.1, \"conf\": 0.87}}' | "
          f"socat - UDP-DATAGRAM:127.0.0.1:{port}")
    print("Ctrl-C to quit.")

    bridge.reset_first_detection()
    try:
        while True:
            time.sleep(1.0)
            first = bridge.get_first_detection()
            best = bridge.snapshot_best()
            buf_size = len(bridge._buffer)
            status = []
            if first:
                status.append(f"first=({first.angle_deg:.1f}°, {first.depth_m:.1f}m, conf={first.confidence:.2f})")
            if best:
                status.append(f"best=({best.angle_deg:.1f}°, {best.depth_m:.1f}m, conf={best.confidence:.2f})")
            print(f"  [buffer={buf_size}] {' | '.join(status) or 'no detections'}")
    except KeyboardInterrupt:
        bridge.stop()
        print("\nStopped.")
