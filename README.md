# Lite3 offline voice assistant

Talk to a DEEP Robotics Lite3 quadruped in Chinese or English. A laptop on the
robot's Wi-Fi turns speech into text, picks a reply and a robot action with a
local LLM, sends the action over the robot's UDP motion interface and speaks
the reply. No cloud services are needed (web search is optional).

Built during a robotics software internship at DEEP Robotics, Hangzhou
(Oct–Nov 2026). Not affiliated with or endorsed by DEEP Robotics. No vendor
SDK, documentation or models are included.

## Pipeline

```
browser UI (hold to talk)
  -> FastAPI server on the laptop (HTTP 8000 / HTTPS 8443, WebSocket)
  -> faster-whisper (STT) -> Llama 3.2 3B GGUF (reply + action JSON) -> Piper (TTS)
  -> robot_controller.py: UDP commands, 20 Hz velocity loop, heartbeat, state stream
```

| File | Role |
|---|---|
| `lite3/server.py` | FastAPI app, WebSocket voice endpoint, action dispatch |
| `lite3/robot_controller.py` | UDP client, 20 Hz velocity loop, state parsing, closed-loop turning |
| `lite3/llm_engine.py` | Chat, action-JSON extraction, optional search hook |
| `lite3/stt_engine.py`, `lite3/tts_engine.py` | faster-whisper and Piper wrappers |
| `lite3/perception_bridge.py`, `lite3/perception/ros_detection_node.py` | Person detections from the robot's perception board (ROS node) to the laptop over UDP |
| `lite3/static/index.html` | Mobile browser UI |
| `lite3/web_search.py` | Optional; needs internet, so it fails over to no results on the robot's Wi-Fi |

Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Running

```bash
pip install -r lite3/requirements.txt
python3 lite3/download_models.py && python3 lite3/download_piper.py
./lite3/make_cert.sh                  # self-signed cert so the browser allows the mic
export LITE3_MOTION_IP=<motion-host-ip>
./lite3/run_server.sh
```

## Limits

- Stand was verified on the robot; the other actions were validated in software.
- Complex multi-step commands were unreliable.
- Inference runs on the laptop, not the robot. The follow-up project moved
  everything onboard: see [lynx-s10-voice-vision](https://github.com/junlengg/lynx-s10-voice-vision).

## Credits

Internship team: Zhu Chenghao, Preetika Magendrakumar, Poh Jun Leng.
Licensed under MIT (see `LICENSE`).
