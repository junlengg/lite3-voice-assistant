"""
UDP Robot Controller for Jueying Lite3.

Implements the full Motion Host Communication Interface (V1.0.8).
All commands are sent via UDP to the motion host on port 43893.

Protocol:
  CommandHead struct (little-endian, 12 bytes):
    uint32_t code            — command code (e.g., 0x21010C0A)
    uint32_t parameters_size — command value (for simple commands with no extra data)
    uint32_t type            — 0 = simple, 1 = complex

Usage:
    from robot_controller import Lite3Controller
    bot = Lite3Controller(ip="<motion-host-ip>")
    bot.stand_up()
    bot.speaker_on()
    bot.move_forward(0.3)   # 0.3 m/s
    ...
"""
import ctypes
import socket
import struct
import time
import threading
from typing import Optional, Tuple
import logging

import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class _StateUpload(ctypes.LittleEndianStructure):
    """Mirror of RobotStateUpload (motion_iface.txt §1.3.1).

    ctypes handles the C alignment/padding, so field offsets are correct.
    """
    _fields_ = [
        ("basic_state", ctypes.c_int),
        ("gait_state", ctypes.c_int),
        ("policy_state", ctypes.c_int),
        ("rpy", ctypes.c_double * 3),
        ("rpy_vel", ctypes.c_double * 3),
        ("xyz_acc", ctypes.c_double * 3),
        ("pos_world", ctypes.c_double * 3),
        ("vel_world", ctypes.c_double * 3),
        ("vel_body", ctypes.c_double * 3),
        ("touch_down_and_stair_trot", ctypes.c_uint),
        ("is_charging", ctypes.c_bool),
        ("error_state", ctypes.c_uint),
        ("motion_state", ctypes.c_int),
        ("battery", ctypes.c_double),
        ("task_state", ctypes.c_int),
        ("is_robot_need_move", ctypes.c_bool),
        ("zero_position_flag", ctypes.c_bool),
        ("is_after_first_start", ctypes.c_bool),
        ("is_voice_ctrl_enable", ctypes.c_bool),
        ("ultrasound", ctypes.c_double * 2),
    ]


STATE_SIZE = ctypes.sizeof(_StateUpload)


class RobotState:
    """Parsed RobotStateUpload from a complete 220-byte 0x0901 frame."""

    def __init__(self, data: bytes):
        self.raw_len = len(data)
        if len(data) < 12:
            raise ValueError("Robot state frame is shorter than its header")

        self.code, payload_size, command_type = struct.unpack_from("<III", data, 0)
        if self.code != 0x0901:
            raise ValueError(f"Expected 0x0901 RobotStateUpload, got 0x{self.code:04X}")
        if (command_type != config.TYPE_COMPLEX or payload_size != STATE_SIZE
                or len(data) != 12 + STATE_SIZE):
            raise ValueError(
                f"Invalid 0x0901 frame: len={len(data)}, "
                f"payload_size={payload_size}, type={command_type}"
            )

        state = _StateUpload.from_buffer_copy(data, 12)
        self.basic_state = state.basic_state
        self.gait_state = state.gait_state
        self.policy_state = state.policy_state
        self.rpy_r, self.rpy_p, self.rpy_y = state.rpy
        self.rpy_vel_r, self.rpy_vel_p, self.rpy_vel_y = state.rpy_vel
        self.xyz_acc_x, self.xyz_acc_y, self.xyz_acc_z = state.xyz_acc
        self.pos_x, self.pos_y, self.pos_z = state.pos_world
        self.vel_world_x, self.vel_world_y, self.vel_world_z = state.vel_world
        self.vel_body_x, self.vel_body_y, self.vel_body_z = state.vel_body
        self.touch_down_stair_trot = state.touch_down_and_stair_trot
        self.is_charging = state.is_charging
        self.error_state = state.error_state
        self.motion_state = state.motion_state
        self.battery = state.battery
        self.task_state = state.task_state
        self.is_robot_need_move = state.is_robot_need_move
        self.zero_position_flag = state.zero_position_flag
        self.is_after_first_start = state.is_after_first_start
        self.is_voice_ctrl_enable = state.is_voice_ctrl_enable
        self.us_fwd, self.us_back = state.ultrasound
        self.timestamp = time.time()

    def __repr__(self):
        return (
            f"<RobotState basic={self.basic_state} gait={self.gait_state} "
            f"vel=({self.vel_body_x:.2f},{self.vel_body_y:.2f}) "
            f"imu_rpy=({self.rpy_r:.2f},{self.rpy_p:.2f},{self.rpy_y:.2f})>"
        )


class Lite3Controller:
    """UDP controller for Jueying Lite3 motion host."""

    def __init__(
        self,
        ip: str = config.MOTION_HOST_IP,
        port: int = config.MOTION_HOST_PORT,
        auto_detect: bool = True,
    ):
        self.ip = ip
        self.port = port
        self.sock: Optional[socket.socket] = None
        self.state: Optional[RobotState] = None
        self._recv_running = False
        self._vel_running = False
        self._recv_thread: Optional[threading.Thread] = None
        self._vel_thread: Optional[threading.Thread] = None
        self._vel_lock = threading.Lock()
        self._target_vel = (0.0, 0.0, 0.0)  # linear_x, linear_y, angular_z
        self._state_seen = False
        # Motion mode matters: axis/velocity commands are only honoured in
        # move mode or AI state. None = unknown (we have not switched yet).
        self._motion_mode: Optional[str] = None
        self._assumed_pose: Optional[str] = None
        self._host_ok = True
        self._spin_thread: Optional[threading.Thread] = None
        self._spin_abort = False

        if auto_detect:
            self.ip, self.port = self._auto_detect()

        self._connect()

    # ---------------------------------------------------------------
    # Connection
    # ---------------------------------------------------------------

    def _new_socket(self) -> socket.socket:
        """Socket bound to the port the motion host streams state to.

        The official network.toml uses target_port = 43897, so a client that
        binds an ephemeral port never receives the 50 Hz RobotStateUpload.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("0.0.0.0", config.LOCAL_PORT))
            logger.debug(f"Bound local port {config.LOCAL_PORT} — state stream target")
        except OSError as e:
            s.bind(("0.0.0.0", 0))
            logger.warning(
                f"Local port {config.LOCAL_PORT} unavailable ({e}) — using "
                f"{s.getsockname()[1]}; robot state may not arrive"
            )
        return s

    def _auto_detect(self) -> Tuple[str, int]:
        """Scan candidate IPs to find which one responds as motion host.

        The winning socket is KEPT for the whole session. The motion host
        latches onto the source endpoint of the first datagram it receives:
        if we close that socket and rebind a new port, the robot keeps
        streaming state to the dead port and ignores commands from the new one.
        """
        logger.debug("Auto-detecting motion host...")
        best_ip, best_port = config.MOTION_HOST_CANDIDATES[0]
        probe = self._new_socket()

        # Three passes: the motion host may still be booting when the server
        # starts, and some firmware answers from a different source address
        # than the one we probed — so we trust any reply we get.
        for attempt in range(3):
            for ip, port in config.MOTION_HOST_CANDIDATES:
                probe.settimeout(0.6)
                try:
                    cmd = self._build_simple(config.CMD_SPEAKER, config.SPEAKER_CHECK)
                    deadline = time.time() + config.UDP_TIMEOUT
                    while time.time() < deadline:
                        probe.sendto(cmd, (ip, port))
                        try:
                            data, addr = probe.recvfrom(config.UDP_RECV_BUFFER)
                        except socket.timeout:
                            continue
                        if (len(data) >= 4 and
                                struct.unpack_from("<I", data, 0)[0] == config.SPEAKER_CHECK_REPLY):
                            logger.info(
                                f"Found motion host at {ip}:{port} "
                                f"(reply: {data[:8].hex()}) "
                                f"via local port {probe.getsockname()[1]}"
                            )
                            self.sock = probe          # keep it — do NOT close
                            return ip, port
                        # Anything else (0x0901/0x0906 state packets) is
                        # unsolicited telemetry — ignore it and keep probing.
                except socket.timeout:
                    pass
                except Exception as e:
                    logger.debug(f"  {ip}:{port} — {e}")
            if attempt < 2:
                time.sleep(0.5)

        self.sock = probe                     # reuse for the session
        logger.error(
            "No motion host answered on UDP. Every robot command will be a "
            "no-op until this is fixed. Check: robot powered on, laptop on the "
            "robot WiFi, and that nothing blocks UDP 43893."
        )
        logger.warning(f"Using default {best_ip}:{best_port} — retrying in background")
        self.ip, self.port = best_ip, best_port
        self._host_ok = False
        threading.Thread(target=self._host_watchdog, args=(probe,), daemon=True).start()
        return best_ip, best_port

    def _host_watchdog(self, probe: socket.socket):
        """Send probes; the state listener owns all reads on this socket."""
        logger.info("Waiting for motion host to answer (retrying every 3s)...")
        while not self._host_ok:
            time.sleep(3.0)
            for ip, port in config.MOTION_HOST_CANDIDATES:
                try:
                    probe.sendto(
                        self._build_simple(config.CMD_SPEAKER, config.SPEAKER_CHECK),
                        (ip, port))
                except OSError as e:
                    logger.debug(f"Motion host probe to {ip}:{port} failed: {e}")

    def _connect(self):
        if self.sock is None:                 # no detection socket to reuse
            self.sock = self._new_socket()
        self.sock.settimeout(config.UDP_TIMEOUT)
        logger.info(
            f"Lite3Controller connected — target {self.ip}:{self.port} "
            f"from local port {self.sock.getsockname()[1]}"
        )
        self._start_heartbeat()

    def _start_heartbeat(self):
        """Verify connection stability with the documented >= 2 Hz heartbeat."""
        if getattr(self, "_hb_thread", None) is not None:
            return
        self._hb_running = True
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()
        logger.debug(f"Heartbeat started at {config.HEARTBEAT_HZ} Hz")

    def _heartbeat_loop(self):
        interval = 1.0 / config.HEARTBEAT_HZ
        payload = struct.pack("<III", config.CMD_HEARTBEAT, 0, config.TYPE_SIMPLE)
        while self._hb_running:
            try:
                self.sock.sendto(payload, (self.ip, self.port))
            except Exception:
                pass
            time.sleep(interval)

    def stop_heartbeat(self):
        self._hb_running = False
        if getattr(self, "_hb_thread", None):
            self._hb_thread.join(timeout=1.0)
            self._hb_thread = None

    def start_state_listener(self):
        """Start the single background reader for robot replies and state."""
        if self._recv_thread and self._recv_thread.is_alive():
            return
        self._recv_running = True
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def stop_state_listener(self):
        self._recv_running = False
        if self._recv_thread:
            self._recv_thread.join(timeout=2.0)
            self._recv_thread = None

    def _recv_loop(self):
        logged_unknown = 0
        while self._recv_running:
            try:
                self.sock.settimeout(1.0)
                data, addr = self.sock.recvfrom(config.UDP_RECV_BUFFER)
            except socket.timeout:
                continue
            except OSError as e:
                if not self._recv_running:
                    break
                logger.warning(f"State receive error; retrying in 1s: {e}")
                time.sleep(1.0)
                continue

            if len(data) < 4:
                continue
            code = struct.unpack_from("<I", data, 0)[0]

            if code == config.SPEAKER_CHECK_REPLY:
                if not self._host_ok:
                    for ip, port in config.MOTION_HOST_CANDIDATES:
                        if ip == addr[0]:
                            self.ip, self.port = ip, port
                            break
                    self._host_ok = True
                    logger.info(
                        f"Motion host found late: {self.ip}:{self.port} "
                        f"(reply {data[:8].hex()}) — commands are live"
                    )
                continue

            if code == config.CMD_STATE_UPLOAD and len(data) >= 176:
                try:
                    self.state = RobotState(data)
                except Exception as e:
                    if logged_unknown < 5:
                        logged_unknown += 1
                        logger.warning(f"State packet {len(data)}B unparsable: {e}")
                    continue
                if not self._state_seen:
                    self._state_seen = True
                    st = self.state
                    logger.info(
                        f"Robot state link live ({st.raw_len}B from {addr[0]}) — "
                        f"basic_state={st.basic_state} "
                        f"voice_control={'ENABLED' if st.is_voice_ctrl_enable else 'DISABLED'} "
                        f"battery={st.battery:.0f}%"
                    )
            elif logged_unknown < 5:
                logged_unknown += 1
                logger.debug(
                    f"RX 0x{code:08X} {len(data)}B from {addr[0]}:{addr[1]}: {data[:24].hex()}"
                )

    # ---------------------------------------------------------------
    # Protocol building blocks
    # ---------------------------------------------------------------

    def _build_simple(self, code: int, value: int = 0) -> bytes:
        """Build a simple command (type=0, 12 bytes).

        Axis values are signed; the wire format is uint32, so mask negatives
        to two's complement instead of letting struct.pack raise.
        """
        return struct.pack("<III",
                           code & 0xFFFFFFFF,
                           value & 0xFFFFFFFF,
                           config.TYPE_SIMPLE)

    def _send(self, payload: bytes):
        """Send UDP datagram to motion host."""
        try:
            self.sock.sendto(payload, (self.ip, self.port))
        except Exception as e:
            logger.error(f"UDP send failed: {e}")

    # ---------------------------------------------------------------
    # Voice Commands (code 0x21010C0A) — simple actions
    # ---------------------------------------------------------------

    def _voice(self, value: int):
        self._send(self._build_simple(config.CMD_VOICE, value))

    def _voice_stop(self):
        self._voice(config.VOICE_STOP)

    def _voice_once(self, value: int, duration: float = 3.0):
        """Fire a voice action exactly once.

        The motion host repeats an action until it receives (0x21010C0A, 0),
        so without the trailing stop the robot waves/turns forever.
        """
        self._voice(value)
        t = threading.Timer(duration, self._voice_stop)
        t.daemon = True
        t.start()

    # The robot ignores 0x21010C0A when its own voice-control flag is off,
    # so stand/sit also have a physical path: the Stand/Sit command (0x21010202).
    def stand_sit_toggle(self):
        self._send(self._build_simple(config.CMD_STAND_SIT))

    def _basic_state(self) -> Optional[int]:
        st = self.state
        if st is None or (time.time() - st.timestamp) > 1.0:
            return None
        return st.basic_state

    def stand_up(self):
        pose = self._current_pose()
        if pose == "standing":
            logger.info("stand_up: already standing — no-op")
            return
        logger.info(f"stand_up → physical toggle (pose={pose or 'unknown'})")
        self.stand_sit_toggle()
        self._assumed_pose = "standing"

    def sit_down(self):
        pose = self._current_pose()
        if pose == "sitting":
            logger.info("sit_down: already sitting — no-op")
            return
        logger.info(f"sit_down → physical toggle (pose={pose or 'unknown'})")
        self.stand_sit_toggle()
        self._assumed_pose = "sitting"

    def _current_pose(self) -> Optional[str]:
        """Best-known pose: live state if fresh, else what we last commanded.

        The stand/sit command (0x21010202) is a pure toggle with no value
        argument, so the only way to get the intended result is to know the
        current pose. When the state stream is missing (another client owns
        it) we fall back to our own memory instead of sending a voice action,
        which does nothing unless the robot's voice-control flag is on.
        """
        bs = self._basic_state()
        if bs == config.BASIC_STATE_SITTING:
            self._assumed_pose = "sitting"
        elif bs in config.BASIC_STATE_UPRIGHT:
            self._assumed_pose = "standing"
        return self._assumed_pose

    def halt(self):          self._voice(config.VOICE_HALT)
    def reset_state(self) -> dict:
        """Clear whatever the robot inherited from a previous run.

        A voice action keeps looping on the robot until it receives
        (0x21010C0A, 0, 0), so a crashed/killed client leaves it moving.
        Called once at server start, before accepting any user command.
        """
        self.stop_moving()                      # zero velocity setpoint
        self._voice(config.VOICE_STOP)          # break the action loop
        time.sleep(0.4)                         # let the motion host settle
        st = self.state
        return {
            "basic_state": getattr(st, "basic_state", None),
            "voice_control": getattr(st, "is_voice_ctrl_enable", None),
            "state_age": round(time.time() - st.timestamp, 2) if st else None,
        }

    # ---------------------------------------------------------------
    # Head movements / look — voice commands, loop until (0x21010C0A, 0)
    # ---------------------------------------------------------------

    def head_down(self):     self._voice_once(config.VOICE_HEAD_DOWN, 1.5)
    def head_up(self):       self._voice_once(config.VOICE_HEAD_UP, 1.5)
    def look_left(self):     self._voice_once(config.VOICE_LOOK_LEFT, 1.5)
    def look_right(self):    self._voice_once(config.VOICE_LOOK_RIGHT, 1.5)
    def turn_left_90(self):  self._spin_async(90.0)
    def turn_right_90(self): self._spin_async(-90.0)
    def turn_180(self):      self._spin_async(180.0)
    def greet(self):         self._voice_once(config.VOICE_GREETING, 3.0)
    def wave(self):          self.greet()    # alias — the robot waves when greeting

    # ---------------------------------------------------------------
    # Speaker Control (code 0x2101030D)
    # ---------------------------------------------------------------

    def speaker_on(self):    self._send(self._build_simple(config.CMD_SPEAKER, config.SPEAKER_ON))
    def speaker_off(self):   self._send(self._build_simple(config.CMD_SPEAKER, config.SPEAKER_OFF))
    def speaker_check(self): self._send(self._build_simple(config.CMD_SPEAKER, config.SPEAKER_CHECK))

    # ---------------------------------------------------------------
    # Mode Switches
    # ---------------------------------------------------------------

    def switch_pose_mode(self):
        self._send(self._build_simple(config.CMD_POSE_MODE))
        self._motion_mode = "pose"

    def switch_move_mode(self):
        self._send(self._build_simple(config.CMD_MOVE_MODE))
        self._motion_mode = "move"

    def switch_navigation_mode(self):
        self._send(self._build_simple(config.CMD_NAVIGATION_MODE))

    def switch_manual_mode(self):
        self._send(self._build_simple(config.CMD_MANUAL_MODE))

    def stop_continuous_action(self):
        self._send(self._build_simple(config.CMD_STOP_ACTION))

    def _ensure_move_mode(self):
        """Velocity commands are ignored in pose mode — switch once if needed.

        The motion host only honours axis commands in move mode or AI state.
        If the robot is standing in pose mode (the default after power-on),
        every move/turn command silently does nothing. We switch at most once
        and remember the mode so we do not spam the robot.
        """
        if self._motion_mode == "move":
            return
        # Already in AI state? Axis commands work there too.
        st = self.state
        if st is not None and getattr(st, "basic_state", None) == 16:
            self._motion_mode = "move"
            return
        logger.info("Ensuring move mode before velocity command")
        # Manual mode selects the UDP client as the speed source; without it
        # the motion host can stay in navigation mode and ignore axis values.
        self.switch_manual_mode()
        time.sleep(0.1)
        self.switch_move_mode()
        time.sleep(0.2)

    # ---------------------------------------------------------------
    # Gait Commands
    # ---------------------------------------------------------------

    def gait_flat_slow(self):   self._send(self._build_simple(config.CMD_FLAT_SLOW))
    def gait_flat_medium(self): self._send(self._build_simple(config.CMD_FLAT_MEDIUM))
    def gait_flat_fast(self):   self._send(self._build_simple(config.CMD_FLAT_FAST))
    def gait_flat_crawl(self):  self._send(self._build_simple(config.CMD_FLAT_CRAWL))
    def gait_rug_grip(self):    self._send(self._build_simple(config.CMD_RUG_GRIP))
    def gait_rug_general(self): self._send(self._build_simple(config.CMD_RUG_GENERAL))
    def gait_rug_h_step(self):  self._send(self._build_simple(config.CMD_RUG_H_STEP))

    # ---------------------------------------------------------------
    # Action Commands (code 0x21010xxx) — robot tricks / physical actions
    # ---------------------------------------------------------------

    def _physical_once(self, code: int, duration: float = 3.0):
        """Send a physical action and auto-stop it after ``duration``.

        Twist and Moonwalk repeat forever until the motion host receives
        CMD_STOP_ACTION (0x21010C0B), so we schedule that after ``duration``.
        Single-shot actions (Hello, Backflip, Jump, Twist Jump, Turn over)
        run once and return by themselves — but sending the stop afterwards
        is harmless, so we use the same helper.
        """
        self._send(self._build_simple(code))
        t = threading.Timer(duration, self._send,
                            (self._build_simple(config.CMD_STOP_ACTION),))
        t.daemon = True
        t.start()

    # Continuous actions — require stop
    def twist(self):    self._physical_once(config.CMD_TWIST, 4.0)
    def moonwalk(self): self._physical_once(config.CMD_MOONWALK, 4.0)

    # One-shot physical actions (robot does the trick once)
    def backflip(self):   self._send(self._build_simple(config.CMD_BACKFLIP))
    def long_jump(self):  self._send(self._build_simple(config.CMD_LONG_JUMP))
    def twist_jump(self): self._send(self._build_simple(config.CMD_TWIST_JUMP))
    def turn_over(self):  self._send(self._build_simple(config.CMD_TURN_OVER))
    def hello(self):      self._send(self._build_simple(config.CMD_HELLO))   # physical wave (requires sitting)

    # Extra safety
    def reset_to_zero_joints(self):   self._send(self._build_simple(config.CMD_RESET_TO_ZERO))
    def soft_emergency_stop(self):    self._send(self._build_simple(config.CMD_SOFT_EMERGENCY))
    def enter_ai_state(self):         self._send(self._build_simple(config.CMD_ENTER_AI))
    def exit_ai_state(self):          self._send(self._build_simple(config.CMD_EXIT_AI))
    def enable_keep_stepping(self, enable: bool = True):
        self._send(self._build_simple(config.CMD_KEEP_STEPPING,
                                       -1 if enable else 2))

    # ---------------------------------------------------------------
    # Axis Velocity Control — must send at >= 20 Hz while moving
    # ---------------------------------------------------------------
    # Manual §1.2.3: axis values are joystick deflection in [-32767, 32767].
    # The per-axis "dead zone" in §1.2.3.2 is real — values inside it are
    # treated as 0. Measured on this robot (jy_exe on the Jetson):
    #   forward raw 6553 -> ~0.05 m/s (still in dead zone)
    #   forward raw 32767 -> ~0.8 m/s
    #   turn raw 9553 -> ~1.5 rad/s
    # So each axis is mapped from speed to raw, starting at its dead-zone
    # edge, otherwise a normal 0.2-0.3 m/s voice command would not move.
    #
    # Sign convention per manual: +forward, +right, +right-turn.
    # Our API uses: +forward, +left, +left-turn — so we negate y and z.

    AXIS_FULL = 32767

    @staticmethod
    def _axis_raw(value: float, vmax: float, dead: int, full: int) -> int:
        """Map a speed to joystick raw, compensating the firmware dead zone."""
        if value == 0.0:
            return 0
        frac = min(abs(value) / vmax, 1.0)
        raw = dead + frac * (full - dead)
        return int(round(raw)) * (1 if value > 0 else -1)

    def move_velocity(self, linear_x: float = 0.0, linear_y: float = 0.0, angular_z: float = 0.0):
        """Set velocity. Must be called at >= 20 Hz in move mode.

        Sign convention (our API): +forward, +left, +left-turn
        """
        # Forward/backward: 0x21010130, dead zone 6553, full ±32767 ≈ 1.0 m/s
        axis_x = self._axis_raw(linear_x, 1.0, 6553, self.AXIS_FULL)
        # Lateral: 0x21010131, dead zone 12553, full ±32767 ≈ 0.5 m/s
        axis_y = self._axis_raw(-linear_y, 0.5, 12553, self.AXIS_FULL)
        # Turn: 0x21010135, dead zone 9553, saturates ~20000 ≈ 1.0 rad/s (measured)
        axis_z = self._axis_raw(-angular_z, 1.0, 9553, 20000)

        self._send(self._build_simple(config.CMD_AXIS_FWD,   axis_x))
        self._send(self._build_simple(config.CMD_AXIS_RIGHT, axis_y))
        self._send(self._build_simple(config.CMD_AXIS_TURN,  axis_z))

    # ---------------------------------------------------------------
    # Continuous velocity thread (handles the 20 Hz requirement)
    # ---------------------------------------------------------------

    def start_velocity_thread(self):
        """Start a background thread that sends the target velocity at 20 Hz."""
        if self._vel_thread and self._vel_thread.is_alive():
            return
        self._vel_running = True
        self._vel_thread = threading.Thread(target=self._vel_loop, daemon=True)
        self._vel_thread.start()

    def stop_velocity_thread(self):
        self._vel_running = False
        self.set_velocity(0, 0, 0)  # stop first
        if self._vel_thread:
            self._vel_thread.join(timeout=2.0)
            self._vel_thread = None

    def set_velocity(self, linear_x: float = 0.0, linear_y: float = 0.0, angular_z: float = 0.0):
        """Set target velocity — safe to call at any rate, thread handles 20 Hz."""
        with self._vel_lock:
            self._target_vel = (linear_x, linear_y, angular_z)

    def _vel_loop(self):
        period = 1.0 / config.VELOCITY_HZ  # 0.05s
        while self._vel_running:
            t0 = time.time()
            with self._vel_lock:
                vx, vy, wz = self._target_vel
            self.move_velocity(vx, vy, wz)
            dt = time.time() - t0
            sleep_time = max(0.0, period - dt)
            time.sleep(sleep_time)

    # ---------------------------------------------------------------
    # High-level convenience methods
    # ---------------------------------------------------------------

    def _ensure_standing(self, timeout: float = 12.0) -> bool:
        """Stand the robot up if it is sitting.

        Axis commands are ignored in the sitting state, so a voice command
        like "walk forward" must stand the robot first. Only a fresh state
        is trusted: the stand/sit command is a toggle, and guessing wrong
        would sit the robot down instead.
        """
        st = self.state
        if st is None or (time.time() - st.timestamp) > 2.0:
            logger.info("_ensure_standing: no fresh state — assuming standing")
            return False
        if st.basic_state != config.BASIC_STATE_SITTING:
            return True

        logger.info("Robot is sitting — standing up before moving")
        self.stand_sit_toggle()
        deadline = time.time() + timeout
        while time.time() < deadline:
            time.sleep(0.1)
            st = self.state
            if st is not None and st.basic_state in config.BASIC_STATE_UPRIGHT:
                time.sleep(0.4)          # let the policy settle
                self._motion_mode = None  # posture change may reset pose/move mode
                logger.info("Robot standing — ready to move")
                return True
        logger.warning("_ensure_standing: robot did not stand in time")
        return False

    def move_forward(self, speed: float = 0.3):
        """Move forward continuously at speed m/s."""
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(linear_x=speed)

    def move_backward(self, speed: float = 0.3):
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(linear_x=-speed)

    def move_left(self, speed: float = 0.2):
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(linear_y=speed)

    def move_right(self, speed: float = 0.2):
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(linear_y=-speed)

    def turn_left(self, rate: float = 1.0):
        """Turn left at rate rad/s (≈1 rad/s = slow turn)."""
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(angular_z=rate)

    def turn_right(self, rate: float = 1.0):
        self._ensure_standing()
        self._ensure_move_mode()
        self.set_velocity(angular_z=-rate)

    def stop_moving(self):
        self._spin_abort = True      # cancel any in-flight closed-loop turn
        self.set_velocity(0, 0, 0)

    # ---------------------------------------------------------------
    # Closed-loop IMU control — uses rpy_yaw from motion-host state
    # ---------------------------------------------------------------

    def _wait_for_fresh_state(self, timeout: float = 2.0) -> bool:
        """Block until we have a fresh state from the motion host."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            st = self.state
            if st is not None and (time.time() - st.timestamp) < 1.0:
                return True
            time.sleep(0.05)
        return False

    @staticmethod
    def _yaw_delta(cur: float, prev: float) -> float:
        """Signed yaw delta in degrees, handles ±180° wrap-around.

        The motion host IMU reports rpy.yaw in degrees (manual §1.3.1),
        approximately in [-180°, +180°]. This unwraps two consecutive
        readings so a single full rotation always gives ±360°.
        """
        d = cur - prev
        if d > 180.0:
            d -= 360.0           # wrapped -180 → +180 going CCW
        elif d < -180.0:
            d += 360.0           # wrapped +180 → -180 going CW
        return d

    def spin_to_angle(self, target_deg: float, rate: float = 0.6,
                      on_yaw=None, timeout: float = 15.0) -> float:
        """Turn in place by ``target_deg`` using closed-loop IMU yaw feedback.

        Args:
            target_deg: rotation angle in degrees (+ = left/CCW, - = right/CW)
            rate:       angular velocity rad/s (sign overridden by target_deg sign)
            on_yaw:     optional callback(accumulated_deg) called every ~50ms while spinning.
                        Great for hooking up human-detection snapshots.
            timeout:    give up after this many seconds (safety)

        Returns:
            Accumulated rotation actually completed (degrees, signed).
        """
        if not self._wait_for_fresh_state():
            logger.error("spin_to_angle: no fresh IMU state — aborting")
            return 0.0

        self._ensure_move_mode()

        dir_sign = 1.0 if target_deg >= 0 else -1.0
        self.set_velocity(angular_z=dir_sign * abs(rate))

        accumulated_deg = 0.0
        prev_yaw = self.state.rpy_y    # rpy.yaw is in DEGREES per manual §1.3.1
        abs_target = abs(target_deg)
        deadline = time.time() + timeout
        self._spin_abort = False

        logger.info(f"spin_to_angle: target={target_deg:.0f}° rate={dir_sign * abs(rate):.2f}rad/s")

        try:
            while accumulated_deg < abs_target and time.time() < deadline:
                if self._spin_abort:
                    logger.info("spin_to_angle: aborted by stop command")
                    break
                if self.state is None:
                    time.sleep(0.05)
                    continue

                cur_yaw = self.state.rpy_y
                d = self._yaw_delta(cur_yaw, prev_yaw)
                prev_yaw = cur_yaw
                accumulated_deg += abs(d)

                if on_yaw is not None:
                    on_yaw(dir_sign * accumulated_deg)

                if accumulated_deg >= abs_target * 0.98:
                    break

                time.sleep(0.05)
        finally:
            self.set_velocity(angular_z=0.0)
            logger.info(f"spin_to_angle: done, accumulated={accumulated_deg:.1f}°")

        return dir_sign * accumulated_deg

    def _timed_turn(self, target_deg: float, rate: float = 0.6):
        """Open-loop turn for when no IMU state is available.

        Runs the angular velocity for the duration the angle would take at
        ``rate``. Less accurate than the closed loop (±10-20 %) but it needs
        no state stream, so UI buttons still turn a robot whose telemetry is
        owned by another client.
        """
        self._ensure_move_mode()
        sign = 1.0 if target_deg >= 0 else -1.0
        duration = abs(target_deg) * 3.141592653589793 / 180.0 / rate
        logger.info(f"_timed_turn: {target_deg:.0f}° open-loop, {duration:.1f}s at {rate} rad/s")
        self._spin_abort = False
        self.set_velocity(angular_z=sign * rate)
        end = time.time() + duration
        while time.time() < end:
            if self._spin_abort:
                logger.info("_timed_turn: aborted by stop command")
                break
            time.sleep(0.05)
        self.set_velocity(angular_z=0.0)

    def _spin_async(self, target_deg: float):
        """Non-blocking closed-loop turn for UI/LLM callers.

        Runs spin_to_angle in a worker thread so the asyncio event loop is not
        blocked for several seconds. When there is no state stream (another
        client owns it) it falls back to an open-loop timed turn.
        """
        if self._spin_thread is not None and self._spin_thread.is_alive():
            logger.info("_spin_async: a turn is already running — ignoring")
            return

        def work():
            done = self.spin_to_angle(target_deg, 0.6, timeout=abs(target_deg) / 30.0 + 5.0)
            if abs(done) < 5.0:
                logger.warning(
                    "_spin_async: closed-loop turn did not run (no state stream) "
                    "— using open-loop timed turn"
                )
                self._timed_turn(target_deg, 0.6)

        self._spin_thread = threading.Thread(target=work, daemon=True)
        self._spin_thread.start()



# ============================================================
# Quick test: run directly to probe and send a safe command
# ============================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  Jueying Lite3 UDP Robot Controller — Test")
    print("=" * 60)

    bot = Lite3Controller(auto_detect=True)
    print(f"\nTarget: {bot.ip}:{bot.port}\n")

    # Start receiving state
    bot.start_state_listener()
    bot.start_velocity_thread()
    time.sleep(0.5)

    print("Robot state (received from motion host, 50 Hz):")
    print(f"  {bot.state}")

    print("\nCommands available:")
    print("  [q] quit   [s] stand up   [d] sit down   [h] halt")
    print("  [f] forward 0.3 m/s   [b] backward 0.3 m/s   [x] stop")
    print("  [L] turn left 90   [R] turn right 90   [T] turn 180")
    print("  [e] greet   [p] pose mode   [m] move mode")
    print("  [1] speaker ON   [0] speaker OFF")

    try:
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "q":
                break
            elif cmd == "s":  bot.stand_up()
            elif cmd == "d":  bot.sit_down()
            elif cmd == "h":  bot.halt(); bot.stop_moving()
            elif cmd == "f":  bot.move_forward(0.3)
            elif cmd == "b":  bot.move_backward(0.3)
            elif cmd == "x":  bot.stop_moving()
            elif cmd == "l":  bot.turn_left_90()
            elif cmd == "r":  bot.turn_right_90()
            elif cmd == "t":  bot.turn_180()
            elif cmd == "e":  bot.greet()
            elif cmd == "p":  bot.switch_pose_mode()
            elif cmd == "m":  bot.switch_move_mode()
            elif cmd == "1":  bot.speaker_on()
            elif cmd == "0":  bot.speaker_off()
            elif cmd:
                print(f"Unknown command: {cmd}")
            time.sleep(0.3)
            if bot.state:
                print(f"  state: {bot.state}")
    except KeyboardInterrupt:
        pass
    finally:
        bot.stop_moving()
        bot.stop_velocity_thread()
        bot.stop_state_listener()
        print("\nStopped.")
