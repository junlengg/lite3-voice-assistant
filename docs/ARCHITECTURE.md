# Lite3 Voice Assistant — Architecture

Offline voice control for the Jueying Lite3 LiDAR quadruped. Speech in → intent → UDP motion commands → spoken reply, all running on a laptop on the robot's WiFi with no internet access.

---

## 1. System topology

```
 ┌─────────────────────────┐        HTTPS/WSS :8443        ┌──────────────────────────┐
 │ Phone / tablet / laptop │ ────────────────────────────► │  Laptop (<laptop-ip>)   │
 │ browser UI (index.html) │        HTTP/WS  :8000         │  FastAPI + AI pipeline   │
 └─────────────────────────┘ ◄──────────────────────────── └───────────┬──────────────┘
                                                                        │ UDP
                                        ┌───────────────────────────────┼──────────────────────┐
                                        │                               │                      │
                          cmd :43893    │        state :43897           │   detections :43898  │
                                        ▼                               ▼                      ▼
                        ┌───────────────────────────┐   ┌──────────────────────────┐  ┌────────────────────┐
                        │ Motion host (QNX MCU)     │   │  (state stream is sent   │  │ Perception host    │
                        │ <motion-host-ip>:43893         │   │   back to the laptop)    │  │ Jetson Xavier NX   │
                        │ joint control, gaits, IMU │   │                          │  │ YOLOv8 + RealSense │
                        └───────────────────────────┘   └──────────────────────────┘  └────────────────────┘
```

Key point: the **motion host is a separate QNX board, not the Jetson**. The Jetson (<motion-host-ip>, same IP as the robot gateway) runs `jy_exe`, the perception app; on this robot the motion host answers on the same IP because the robot's internal network NATs to it. The laptop receives the 50 Hz state stream on UDP **43897** and sends commands to **43893**.

| Host | Address | Role |
|------|---------|------|
| Laptop | <laptop-ip> | UI server, STT, LLM, TTS, motion client |
| Motion host (MCU) | <motion-host-ip>:43893 | Executes all motion/pose/action commands |
| Perception host (Jetson) | <motion-host-ip> (`jy_exe`) | LiDAR/camera app, optional ROS detection node |
| Phone / Retroid | <phone-ip> | Browser client |

---

## 2. Software components

| File | Responsibility |
|------|----------------|
| `server.py` | FastAPI app: HTTP 8000, HTTPS 8443, WebSocket `/ws/voice`, action dispatch, perception orchestrator |
| `robot_controller.py` | `Lite3Controller` — UDP client, 20 Hz velocity loop, state parser, closed-loop turning |
| `config.py` | All IPs, ports, command codes, model paths |
| `llm_engine.py` | Llama 3.2 3B chat + action-JSON extraction + web-search hook |
| `stt_engine.py` | faster-whisper (small, int8, CPU) |
| `tts_engine.py` | Piper `zh_CN-huayan-medium`, 22 050 Hz WAV |
| `perception_bridge.py` | UDP listener for human detections, rolling 30 s buffer |
| `perception/ros_detection_node.py` | Runs on the Jetson: YOLOv8 person detection → UDP JSON |
| `static/index.html` | Mobile UI (push-to-talk, chat, quick-action chips, live state) |
| `probe_robot.py` | Network/protocol probe (speaker check, stand/sit, heartbeat) |
| `test_motion.py` | Standalone motion test without the server |
| `deploy.py`, `GO_DEPLOY.sh`, `run_server.sh` | Deployment helpers |

---

## 3. Startup sequence

`server.py` → `startup()`:

1. Load STT (Whisper), TTS (Piper), LLM (Llama GGUF), construct `Lite3Controller`.
2. `bot.start_state_listener()` — binds UDP **43897**, parses 0x0901 state packets.
3. `bot.start_velocity_thread()` — **required**: the 20 Hz loop is the only thing that actually transmits velocity.
4. `bridge.start()` — binds UDP 43898 for perception.
5. `bot.stop_moving()` + `reset_state()` — clears stale setpoints from a previous run.
6. `llm.warmup()` — pre-fills the system prompt so the first reply is fast.
7. HTTP (8000) starts immediately; HTTPS (8443) starts ~3 s later so it does not race the HTTP lifespan startup.

---

## 4. Request flows

### 4.1 Voice (push-to-talk)

```
Browser MediaRecorder (WebM/Opus)
  → base64 JSON {"type":"audio","base64":...,"format":"webm"}
  → STT.transcribe_audio_bytes()            → {"type":"stt","text":"往前走"}
  → LLM.chat_with_search()
  → reply text + <|ACTION_JSON|>{...}<|END_ACTION|>
  → execute_action()                        → UDP to 43893
  → {"type":"llm","reply":...,"action":{...}}
  → TTS.synthesize() → {"type":"tts","wav_base64":...}
```

The browser plays the WAV locally; the robot's own speaker is not used for replies.

### 4.2 Text / quick-action chips

- `{"type":"text","text":"..."}` runs the same pipeline minus STT.
- `{"type":"action","name":"stand_up"}` fires the UDP command immediately, then asks the LLM for a short spoken confirmation (explicitly told not to emit a second action).

### 4.3 Robot state

Motion host streams `0x0901` packets at 50 Hz to the laptop's port 43897 (`ctypes` little-endian struct, ~220 bytes): roll/pitch/yaw, body velocity, IMU acceleration, `basic_state`, `voice_control`, battery. Used for:

- deciding whether the robot is sitting before moving,
- closed-loop turn tracking (`rpy.yaw` is in **degrees**),
- `/api/state` for the UI.

### 4.4 Seek-human (optional)

1. Stand → spin 360° at 0.6 with `on_yaw` snapshots.
2. Perception node publishes `{"angle","depth","conf"}` datagrams to 43898.
3. Take the first detection seen during the spin, correct yaw, walk forward, stop by estimated distance or a strong vertical-acceleration spike.

---

## 5. UDP protocol (motion host)

All commands are **12-byte SimpleCMD** packets:

```
struct.pack("<III", cmd_code, value, 0)     # little-endian, type = 0 (simple)
```

The motion host acknowledges commands with a reply (`0x11050F08`-family); the state stream is separate and unsolicited.

### 5.1 Command families

| Purpose | Code | Value |
|---------|------|-------|
| Stand/sit toggle | `0x21010202` | — |
| Heartbeat | `0x21040001` | — (10 Hz) |
| Manual mode | `0x21010C02` | — |
| Move mode | `0x21010D06` | — |
| Axis forward/back | `0x21010130` | joystick ±32767 |
| Axis lateral | `0x21010131` | joystick ±32767 |
| Axis turn | `0x21010135` | joystick ±20000 |
| Voice gesture | `0x21010C0A` | `VOICE_*` (1 stand, 3 forward, 5 left …) |
| Gait | `0x21010300/307/303` | slow / medium / fast |
| Tricks | `0x21010204` twist, `0x21010205` turn-over, `0x2101030C` moonwalk, `0x21010502` backflip … |
| Emergency stop | `0x21020C0E` | — |

Axis codes (not the navigation-mode speed codes `0x0140/45/4A`) are the ones that work in **move mode**.

### 5.2 Axis scaling

Firmware ignores small joystick values, so the mapping adds the dead-zone offset:

```
raw = sign(v) * (dead + |v|/vmax * (full - dead))
```

| Axis | vmax | dead | full |
|------|------|------|------|
| forward | 1.0 m/s | 6553 | 32767 |
| lateral | 0.5 m/s | 12553 | 32767 |
| turn | 1.0 rad/s | 9553 | 20000 |

Example: `speed=0.3` forward → raw `14417`.

### 5.3 Watchdogs

- Velocity must be sent at **≥ 20 Hz**; the robot stops if it receives nothing for **250 ms**. `start_velocity_thread()` handles this.
- A client that stops sending heartbeats is deregistered and its commands are then ignored — hence 10 Hz heartbeats.
- Commands are only honoured **standing** and in **move mode**, so `_ensure_standing()` and `_ensure_move_mode()` run before any movement.

### 5.4 Velocity path

```
move_forward(0.3)
  └─ _ensure_standing()          # sits → stand + wait for basic_state 4..9
  └─ _ensure_move_mode()         # manual mode + move mode
  └─ set_velocity(0.3, 0, 0)     # just stores _target_vel
       └─ _vel_loop @20 Hz       # → three axis packets to 43893
  └─ sleep(duration_sec) → stop_moving()
```

`set_velocity()` alone does nothing — that is the single most common cause of "voice recognized but robot doesn't move".

### 5.5 Closed-loop turns

`spin_to_angle(target_deg)`: set angular velocity, integrate `_yaw_delta(cur, prev)` from IMU yaw (degrees, wrapped ±180°), stop at 98 % of target or on timeout, with an abort flag for "stop".

---

## 6. LLM layer

- Model: Llama-3.2-3B-Instruct Q4_K_M, 4096 ctx, 8 CPU threads, `llama_cpp`.
- System prompt defines the persona, the full action vocabulary, pose prerequisites (backflip needs sitting, twist needs standing), and the output contract.
- Actions are emitted out-of-band:

```
<|ACTION_JSON|>{"action":"move_forward","params":{"speed":0.3,"duration_sec":3.0}}<|END_ACTION|>
```

- `_extract_action()` is tolerant: it scans **every** `ACTION_JSON` block with `json.JSONDecoder.raw_decode()` (trailing text no longer breaks parsing) and falls back to a regex on `"action"`.
- Real-time questions emit `<|SEARCH|>query<|END_SEARCH|>`; `web_search.py` supplies results and the model answers from them. Without internet the model answers from context.
- Conversation history is kept in memory per engine instance; `clear` resets it.

---

## 7. WebSocket protocol (`/ws/voice`)

Client → server

| Message | Meaning |
|---------|---------|
| `{"type":"text","text":"…"}` | Direct text command |
| `{"type":"audio","base64":"…","format":"webm"}` | Recorded speech |
| `{"type":"action","name":"…"}` | Quick-action button |
| binary (`uint32_le rate` + PCM16) | Raw PCM path (reserved) |

Server → client

| Message | Meaning |
|---------|---------|
| `{"type":"stt","text":"…"}` | Recognized speech |
| `{"type":"llm","reply":"…","action":{…}}` | Reply + parsed action |
| `{"type":"action","name":"…","status":"ok"}` | Execution result |
| `{"type":"tts","wav_base64":"…"}` | Audio to play |
| `{"type":"error","message":"…"}` | Failure |

---

## 8. UI (`static/index.html`)

Single mobile-first page served at `/`. Push-to-talk button (MediaRecorder), chat transcript, quick chips (stand, sit, tricks, seek human), live status/state from `/api/state`, and a banner when the page is not on a secure context (Android hides microphone permission on plain HTTP → use 8443).

---

## 9. Configuration & models

Everything lives in `config.py`:

```python
MOTION_HOST_IP   = "<motion-host-ip>"
MOTION_HOST_PORT = 43893
LOCAL_PORT       = 43897          # state stream
VELOCITY_HZ      = 20
HEARTBEAT_HZ     = 10
SERVER_PORT      = 8000           # HTTP
SERVER_SECURE_PORT = 8443         # HTTPS (microphone)
```

Models (**not included in this archive**, ~2 GB):

| Model | Path | Size |
|-------|------|------|
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | `models/` | ~1.9 GB |
| faster-whisper `small` | HF cache | ~480 MB |
| Piper `zh_CN-huayan-medium` | `models/piper/` | ~60 MB |

Restore with `python3 download_models.py` and `python3 download_piper.py` (needs internet once).

---

## 10. Running

```bash
# Robot side (Jetson): make sure the perception/motion app is alive
ssh <user>@<motion-host-ip>
sudo systemctl start jy_exe.service     # must own UDP 43893

# Laptop
cd lite3_ai
python3 server.py
# text UI:  http://<laptop-ip>:8000/
# voice UI: https://<laptop-ip>:8443/   (accept the self-signed cert)
```

Standalone checks:

```bash
python3 probe_robot.py --move   # reachability, stand/sit, motion probe
python3 test_motion.py          # no server running
```

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| Speech recognized, no motion | `jy_exe` not running (43893 dead), or velocity thread not started, or robot sitting |
| Commands ignored after a while | Heartbeat too slow — client deregistered (10 Hz fixes this) |
| Robot stands but won't walk | Not in move mode, or axis values inside the firmware dead zone |
| Robot only twitches / no smooth walk | Packets slower than 20 Hz → 250 ms watchdog stops it |
| No microphone permission | Page loaded over HTTP; use HTTPS 8443 (`make_cert.sh`) |
| Motion host silent right after power-on | MCU needs ~3–5 min to boot |
| Turns are wildly wrong | Yaw unit confusion — IMU yaw is degrees, not radians |

---

## 12. Safety

- All movement is time-bounded in the server (`duration_sec`, default 3 s) and auto-stopped in a `finally` block.
- `stop` sends both zero velocity and the firmware halt.
- `emergency_stop` (`0x21020C0E`) is available as a voice action and a UI chip.
- Turn routines abort on the stop flag and have hard timeouts.
