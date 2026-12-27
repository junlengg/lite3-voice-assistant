"""
Configuration for Jueying Lite3 AI Voice Assistant.

All IPs, ports, model paths, and constants live here.
"""
import os
from pathlib import Path

# ============================================================
# Robot Network — change these after connecting to robot WiFi
# ============================================================

# Candidate motion hosts, comma-separated "ip:port" in LITE3_MOTION_CANDIDATES.
MOTION_HOST_CANDIDATES = [
    (h.rsplit(":", 1)[0], int(h.rsplit(":", 1)[1]))
    for h in os.environ.get("LITE3_MOTION_CANDIDATES", "").split(",") if ":" in h
]

# Reply code of the speaker check — used to tell a real probe answer apart
# from the robot's unsolicited state packets (0x0901 / 0x0906).
SPEAKER_CHECK_REPLY = 0x11050F08

# Override with known-good values here once confirmed
MOTION_HOST_IP = os.environ.get("LITE3_MOTION_IP", "192.0.2.10")  # set LITE3_MOTION_IP
MOTION_HOST_PORT = int(os.environ.get("LITE3_MOTION_PORT", "43893"))
if not MOTION_HOST_CANDIDATES:
    MOTION_HOST_CANDIDATES = [(MOTION_HOST_IP, MOTION_HOST_PORT)]

# Perception host (Jetson Xavier NX) — for ROS topics later
PERCEPTION_HOST_IP = os.environ.get("LITE3_PERCEPTION_IP", "192.0.2.11")  # set LITE3_PERCEPTION_IP
PERCEPTION_HOST_PORT = 43899   # perception host control commands

# ============================================================
# UDP Protocol Constants (from Motion Interface Manual)
# ============================================================

# Command codes
CMD_VOICE           = 0x21010C0A   # voice action commands
CMD_SPEAKER         = 0x2101030D   # speaker on/off/check
CMD_POSE_MODE       = 0x21010D05   # switch to pose mode
CMD_MOVE_MODE       = 0x21010D06   # switch to move mode
CMD_NAVIGATION_MODE = 0x21010C03   # switch to navigation mode (AI-driven)
CMD_MANUAL_MODE     = 0x21010C02   # switch to manual mode
CMD_STOP_ACTION     = 0x21010C0B   # stop continuous actions (Twist, Moonwalk)
CMD_STAND_SIT       = 0x21010202   # toggle stand/sit (physical, official-app button)
CMD_RESET_TO_ZERO   = 0x21010C05   # initialize joints to zero position
CMD_SOFT_EMERGENCY  = 0x21020C0E   # software emergency stop
CMD_KEEP_STEPPING   = 0x21010C06   # keep stepping mode (values: -1=Enable, 2=Disable)
CMD_ENTER_AI        = 0x21010528   # enter AI state
CMD_EXIT_AI         = 0x2101052B   # exit AI state

# Axis commands (Simple, type=0) — work in Move Mode and AI State (§1.2.3.2)
# Value range matches joystick axis values: [-6553, 6553] = max linear speed,
# [-12553, 12553] = max lateral, [-9553, 9553] = max turn.
# Send at >= 20 Hz in move mode; robot stops if no packet for 250 ms.
# Sign per manual:  +forward, +right, +right-turn
CMD_AXIS_FWD   = 0x21010130   # linear.x,  positive = forward
CMD_AXIS_RIGHT = 0x21010131   # linear.y,  positive = move right
CMD_AXIS_TURN  = 0x21010135   # angular.z, positive = turn right (CW)

# Action commands (all simple, type=0)
CMD_TWIST           = 0x21010204
CMD_TURN_OVER       = 0x21010205
CMD_MOONWALK        = 0x2101030C
CMD_BACKFLIP        = 0x21010502
CMD_HELLO           = 0x21010507
CMD_LONG_JUMP       = 0x2101050B
CMD_TWIST_JUMP      = 0x2101020D

# Gait commands
CMD_FLAT_SLOW       = 0x21010300
CMD_FLAT_MEDIUM     = 0x21010307
CMD_FLAT_FAST       = 0x21010303
CMD_FLAT_CRAWL      = 0x21010406
CMD_RUG_GRIP        = 0x21010402
CMD_RUG_GENERAL     = 0x21010401
CMD_RUG_H_STEP      = 0x21010407

# Voice command values (sent with CMD_VOICE code)
VOICE_STOP          = 0
VOICE_STAND_UP      = 1
VOICE_SIT_DOWN      = 2
VOICE_MOVE_FWD      = 3
VOICE_MOVE_BACK     = 4
VOICE_MOVE_LEFT     = 5
VOICE_MOVE_RIGHT    = 6
VOICE_HALT          = 7
VOICE_HEAD_DOWN     = 8
VOICE_HEAD_UP       = 9
VOICE_LOOK_LEFT     = 11
VOICE_LOOK_RIGHT    = 12
VOICE_TURN_LEFT_90  = 13
VOICE_TURN_RIGHT_90 = 14
VOICE_TURN_180      = 15
VOICE_GREETING      = 22

# Speaker values (sent with CMD_SPEAKER code)
SPEAKER_OFF         = 0
SPEAKER_ON          = 1
SPEAKER_CHECK       = 2

# Command types
TYPE_SIMPLE = 0
TYPE_COMPLEX = 1

# Heartbeat (required: the motion host tracks clients by it, minimum 2 Hz).
# The motion host drops a silent client and then ignores its commands, so we
# send well above the documented minimum.
CMD_HEARTBEAT = 0x21040001
HEARTBEAT_HZ = 10

# Local port the motion host streams robot state to (network.toml: target_port).
# Commands still go TO the motion host on 43893.
LOCAL_PORT = 43897

# Basic states reported by the motion host (robot_basic_state)
BASIC_STATE_SITTING = 1
BASIC_STATE_UPRIGHT = (4, 5, 6, 9)   # prepare / sit-to-stand / torque control / posture

# State upload code (received from motion host, 50 Hz)
CMD_STATE_UPLOAD = 0x0901

# ============================================================
# Application Settings
# ============================================================

# FastAPI WebSocket server (serves web frontend + AI pipeline)
# Two listeners are started together:
#   8000 = plain HTTP  -> same URL as always, zero setup, text commands work
#   8443 = HTTPS       -> needed for the browser microphone permission
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
SERVER_SECURE_PORT = 8443
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"

# UDP communication
UDP_SEND_BUFFER = 4096
UDP_RECV_BUFFER = 8192
UDP_TIMEOUT = 2.0          # seconds for receive
VELOCITY_HZ = 20           # velocity commands must be sent >= 20 Hz

# ============================================================
# Model Paths — all models downloaded ONCE with internet, bundled for offline use
# ============================================================
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# LLM — Llama 3.2 3B, quantized (downloaded from hf-mirror / bartowski repo)
LLM_MODEL_PATH = MODEL_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
LLM_CONTEXT_SIZE = 4096
LLM_THREADS = 8            # 10C/20T CPU — use 8 threads for LLM
LLM_GPU_LAYERS = 0         # CPU inference (no NVIDIA GPU, iGPU limited)

# STT — Whisper
STT_MODEL_SIZE = "small"   # tiny/base/small/medium
STT_LANGUAGE = "zh"        # primary language (Chinese), can switch to "en"
STT_USE_FP16 = False       # CPU only, use int8

# TTS — Piper
# zh_CN-huayan: female voice (recommended, natural)
# zh_CN-chaowen: male voice (alternative)
TTS_MODEL_NAME = "zh_CN-huayan-medium"
TTS_VOICE_PATH = "zh/zh_CN/huayan/medium/zh_CN-huayan-medium"
TTS_RATE = 1.0
TTS_VOLUME = 1.0
