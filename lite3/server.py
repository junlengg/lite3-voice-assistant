"""
FastAPI WebSocket Server — glues STT → LLM → TTS → Robot Controller.

The Android controller (Retroid Pocket 3 Plus) opens the web UI in its browser,
captures mic audio, sends PCM bytes over WebSocket, and receives:
  1. TTS audio bytes (WAV) for speaker playback
  2. Action confirmation JSON
  3. LLM text reply (for on-screen display)

No internet required — everything is served from this laptop.

Start:  uvicorn server:app --host 0.0.0.0 --port 8000
Then open: http://<laptop-ip>:8000/  on Android browser
"""
import asyncio
import io
import json
import struct
import threading
import time
import base64
import logging
from pathlib import Path
from typing import Optional
import contextlib

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

import config
from stt_engine import STTEngine
from tts_engine import TTSEngine
from llm_engine import LLMEngine
from robot_controller import Lite3Controller
from perception_bridge import PerceptionBridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s")
logger = logging.getLogger("server")

app = FastAPI(title="Lite3 AI Voice Assistant")

# Mount static frontend (fully offline — no CDN)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ============================================================
# Singleton engines (loaded once at startup)
# ============================================================

_stt: Optional[STTEngine] = None
_tts: Optional[TTSEngine] = None
_llm: Optional[LLMEngine] = None
_bot: Optional[Lite3Controller] = None
_bridge: Optional[PerceptionBridge] = None


def get_engines():
    global _stt, _tts, _llm, _bot, _bridge
    if _stt is None:
        _stt = STTEngine()
    if _tts is None:
        _tts = TTSEngine()
    if _llm is None:
        _llm = LLMEngine()
    if _bot is None:
        _bot = Lite3Controller(auto_detect=True)
    if _bridge is None:
        _bridge = PerceptionBridge()
    return _stt, _tts, _llm, _bot, _bridge


# ============================================================
# Robot Action Executor
# ============================================================

def execute_action(action: dict, bot: Lite3Controller) -> str:
    """Execute a parsed robot action via UDP. Returns status message."""
    if not action or action.get("action") == "no_action":
        return "no_action"

    name = action.get("action", "")
    params = action.get("params", {})

    # Safety limit: if moving, we stop after a duration
    duration = params.get("duration_sec", 3.0)

    mapping = {
        # Posture
        "stand_up":          lambda: bot.stand_up(),
        "sit_down":          lambda: bot.sit_down(),
        "toggle_pose":       lambda: bot.stand_sit_toggle(),

        # Movement — auto-stop handled below
        "stop":              lambda: (bot.stop_moving(), bot.halt()),
        "turn_left_90":      lambda: bot.turn_left_90(),
        "turn_right_90":     lambda: bot.turn_right_90(),
        "turn_180":          lambda: bot.turn_180(),
        "turn_left":         lambda: bot.turn_left(params.get("rate", 1.0)),
        "turn_right":        lambda: bot.turn_right(params.get("rate", 1.0)),
        "move_forward":      lambda: bot.move_forward(params.get("speed", 0.3)),
        "move_backward":     lambda: bot.move_backward(params.get("speed", 0.3)),
        "move_left":         lambda: bot.move_left(params.get("speed", 0.2)),
        "move_right":        lambda: bot.move_right(params.get("speed", 0.2)),

        # Head / look / voice gestures
        "head_down":         lambda: bot.head_down(),
        "head_up":           lambda: bot.head_up(),
        "look_left":         lambda: bot.look_left(),
        "look_right":        lambda: bot.look_right(),
        "greet":             lambda: bot.greet(),
        "wave":              lambda: bot.wave(),

        # Physical tricks (robot does them once or auto-stops)
        "twist":             lambda: bot.twist(),
        "moonwalk":          lambda: bot.moonwalk(),
        "backflip":          lambda: bot.backflip(),
        "long_jump":         lambda: bot.long_jump(),
        "twist_jump":        lambda: bot.twist_jump(),
        "turn_over":         lambda: bot.turn_over(),
        "hello":             lambda: bot.hello(),

        # Speaker
        "speaker_on":        lambda: bot.speaker_on(),
        "speaker_off":       lambda: bot.speaker_off(),

        # Gait
        "gait_flat_slow":    lambda: bot.gait_flat_slow(),
        "gait_flat_medium":  lambda: bot.gait_flat_medium(),
        "gait_flat_fast":    lambda: bot.gait_flat_fast(),

        # Mode / safety
        "switch_pose_mode":  lambda: bot.switch_pose_mode(),
        "switch_move_mode":  lambda: bot.switch_move_mode(),
        "switch_manual_mode": lambda: bot.switch_manual_mode(),
        "reset_joints":      lambda: bot.reset_to_zero_joints(),
        "emergency_stop":    lambda: bot.soft_emergency_stop(),
        "stop_action":       lambda: bot.stop_continuous_action(),
        "enter_ai":          lambda: bot.enter_ai_state(),
        "exit_ai":           lambda: bot.exit_ai_state(),
        "keep_stepping_on":  lambda: bot.enable_keep_stepping(True),
        "keep_stepping_off": lambda: bot.enable_keep_stepping(False),

        # Long-running orchestrator — handled specially in _process_text, not here
        "seek_human":        None,
    }

    handler = mapping.get(name)
    if handler:
        try:
            # Movement blocks while standing up (up to ~12 s) and runs for
            # `duration`. Keep it off the asyncio event loop so the voice UI
            # keeps streaming while the robot walks.
            if name in ("move_forward", "move_backward", "move_left",
                        "move_right", "turn_left", "turn_right"):
                def _run_move():
                    try:
                        handler()
                        time.sleep(duration)
                    finally:
                        bot.stop_moving()
                threading.Thread(target=_run_move, daemon=True).start()
                logger.debug(f"Executed robot action: {name} params={params}")
                return f"ok:{name}"

            handler()
            logger.debug(f"Executed robot action: {name} params={params}")
            # Confirm the robot is actually alive and report what it is doing
            st = getattr(bot, "state", None)
            if st is None or (time.time() - st.timestamp) > 2.0:
                logger.debug("  no fresh robot state after action")
            else:
                logger.debug(
                    f"  robot now: basic_state={st.basic_state} "
                    f"voice_control={'ENABLED' if st.is_voice_ctrl_enable else 'DISABLED'}"
                )
            return f"ok:{name}"
        except Exception as e:
            logger.error(f"Action {name} failed: {e}")
            return f"error:{e}"
    else:
        logger.warning(f"Unknown robot action: {name}")
        return f"unknown:{name}"


# ============================================================
# HTTP API endpoints
# ============================================================

@app.get("/api/health")
async def health():
    """Health check + model info."""
    try:
        stt, tts, llm, bot, bridge = get_engines()
        st = getattr(bot, "state", None)
        state_age = round(time.time() - st.timestamp, 2) if st else None
        state_ok = state_age is not None and state_age < 1.0
        host_ok = getattr(bot, "_host_ok", True)
        return JSONResponse({
            "status": "ok" if state_ok else "degraded",
            "motion_host": f"{bot.ip}:{bot.port}",
            "robot_link": "ok" if state_ok else ("searching" if not host_ok else "stale"),
            "perception": "listening" if bridge.available() else "unavailable",
            "state_age_s": state_age,
            "state_stream": "ok" if state_ok else "missing",
            "server": f"{config.SERVER_HOST}:{config.SERVER_PORT}",
            "llm_model": config.LLM_MODEL_PATH.name,
        })
    except Exception as e:
        return JSONResponse({"status": "degraded", "error": str(e)})


@app.get("/api/state")
async def robot_state():
    """Live robot telemetry — use this to diagnose 'robot does not move'."""
    try:
        stt, tts, llm, bot, bridge = get_engines()
        st = getattr(bot, "state", None)
        if st is None:
            return JSONResponse({"available": False,
                                 "reason": "no state packets received yet"})
        return JSONResponse({
            "available": True,
            "age_s": round(time.time() - st.timestamp, 2),
            "basic_state": st.basic_state,
            "gait_state": st.gait_state,
            "motion_state": st.motion_state,
            "voice_ctrl_enable": st.is_voice_ctrl_enable,
            "battery_pct": round(st.battery, 1),
            "rpy": [round(st.rpy_r, 3), round(st.rpy_p, 3), round(st.rpy_y, 3)],
            "vel_body": [round(st.vel_body_x, 3), round(st.vel_body_y, 3),
                         round(st.vel_body_z, 3)],
            "error_state": st.error_state,
            "motion_mode": bot._motion_mode,
        })
    except Exception as e:
        return JSONResponse({"available": False, "error": str(e)})


@app.get("/")
async def serve_index():
    """Serve web UI from static dir (index.html must be named index.html)."""
    from fastapi.responses import FileResponse
    return FileResponse(str(static_dir / "index.html"))


# ============================================================
# WebSocket — main voice pipeline
# ============================================================

@app.websocket("/ws/voice")
async def voice_pipeline(ws: WebSocket):
    """
    WebSocket protocol:
      Client → Server:
        JSON text message: {"type": "text", "text": "..."}           # direct text input (debug)
        Binary message (first 4 bytes = sample_rate uint32_le, rest = 16-bit signed PCM mono)

      Server → Client (all JSON text):
        {"type": "stt",    "text": "..."}                              # recognized speech
        {"type": "llm",    "reply": "...", "action": {...} | null}     # LLM reply + action
        {"type": "action", "name": "...", "status": "ok" | "error"}    # robot action result
        {"type": "tts",    "wav_base64": "..."}                        # TTS audio to play
        {"type": "error",  "message": "..."}                           # error
    """
    await ws.accept()
    logger.info("WebSocket connected")

    stt, tts, llm, bot, bridge = get_engines()

    try:
        while True:
            msg = await ws.receive()

            if msg["type"] == "websocket.disconnect":
                break

            # --- Text message (direct chat, no STT, OR base64 audio) ---
            if msg["type"] == "websocket.receive" and "text" in msg:
                try:
                    data = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type", "text")

                if msg_type == "text":
                    user_text = data.get("text", "").strip()
                    if user_text:
                        await _process_text(user_text, stt, tts, llm, bot, ws)

                elif msg_type == "action":
                    # Direct robot command — fire UDP instantly, then ask
                    # the LLM for a natural-language reply so the UI is
                    # not silent. The LLM is explicitly told NOT to issue
                    # another robot action (we already did that).
                    name = data.get("name", "")

                    if name in ("seek_human", "spin_360"):
                        # Long-running (~10 s). Offload to a thread so the
                        # event loop keeps streaming state to the UI.
                        await ws.send_json({"type": "action", "action": name,
                                            "result": f"started:{name}"})
                        if name == "seek_human":
                            bridge = get_engines()[4]
                            try:
                                res = await asyncio.to_thread(
                                    seek_human_orchestrator, bot, bridge)
                                reply = _format_seek_reply(res)
                            except Exception as e:
                                logger.error(f"seek_human failed: {e}")
                                reply = "找人的时候出了点问题。"
                        else:
                            try:
                                deg = await asyncio.to_thread(
                                    bot.spin_to_angle, 360.0, 0.6)
                                reply = f"转了一圈，实际转了{abs(deg):.0f}度。"
                            except Exception as e:
                                logger.error(f"spin_360 failed: {e}")
                                reply = "转身的时候出了点问题。"
                        await _send_reply(reply, tts, ws)
                        continue

                    result = execute_action({"action": name, "params": {}}, bot)
                    await ws.send_json({"type": "action", "action": name, "result": result})
                    await _direct_action_reply(name, llm, tts, ws)

                elif msg_type == "audio":
                    # Base64-encoded WebM/Opus/Ogg audio from browser MediaRecorder
                    try:
                        audio_bytes = base64.b64decode(data.get("base64", ""))
                        mime = data.get("format", "webm")
                        if len(audio_bytes) < 100:
                            continue
                        user_text = stt.transcribe_audio_bytes(audio_bytes, mime)
                        if not user_text:
                            continue
                        await ws.send_json({"type": "stt", "text": user_text})
                        await _process_text(user_text, stt, tts, llm, bot, ws)
                    except Exception as e:
                        logger.error(f"Audio decode error: {e}")
                        await ws.send_json({"type": "error", "message": str(e)})

            # --- Binary message (raw PCM from AudioWorklet — future) ---
            elif msg["type"] == "websocket.receive" and "bytes" in msg:
                raw = msg["bytes"]
                if len(raw) < 4:
                    continue
                sample_rate = struct.unpack("<I", raw[:4])[0]
                pcm_data = raw[4:]
                try:
                    user_text = stt.transcribe_pcm(pcm_data, sample_rate)
                    if not user_text:
                        continue
                    await ws.send_json({"type": "stt", "text": user_text})
                    await _process_text(user_text, stt, tts, llm, bot, ws)
                except Exception as e:
                    logger.error(f"Pipeline error: {e}")
                    await ws.send_json({"type": "error", "message": str(e)})

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    # The state listener belongs to the process, not this socket — leave it running.


async def _send_reply(reply: str, tts: TTSEngine, ws: WebSocket):
    """Send a chat sentence + its TTS audio to the browser."""
    if not reply.strip():
        return
    await ws.send_json({"type": "llm", "reply": reply})
    wav_bytes = tts.synthesize(reply)
    if wav_bytes:
        await ws.send_json({
            "type": "tts",
            "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
            "sample_rate": tts.sample_rate,
        })


async def _direct_action_reply(name: str, llm: LLMEngine, tts: TTSEngine, ws: WebSocket):
    """Generate a natural-language reply after a direct-action chip click.

    The robot command has already been fired as a UDP packet — this just
    gives the LLM a chance to say something like "好的，正在挥手" so the
    UI is not silent. We explicitly forbid it from issuing another action.
    """
    try:
        hint = (
            f"用户点击了快捷按钮，我已执行机器人动作 {name}。"
            f"请只用中文回复一句简短自然的话告诉我你正在做什么，"
            f"机器人动作必须是 no_action，不要再发出任何新的动作指令。"
        )
        reply, _ = llm.chat(hint, max_new_tokens=256)
        clean = _strip_action_block(reply)
        await _send_reply(clean, tts, ws)
    except Exception as e:
        logger.error(f"Direct-action reply failed: {e}")


def seek_human_orchestrator(bot: Lite3Controller, bridge: PerceptionBridge) -> dict:
    """360° closed-loop spin + walk-to-first-human-seen.

    Runs synchronously in a thread (spins ~10 s at 0.6 rad/s).
    Robot must be standing before this is called (caller is responsible).

    Returns dict:
      {"found": bool, "angle_deg": float, "depth_m": float, "spin_deg": float,
       "note": str}
    """
    import time

    # Ensure standing
    logger.info("seek_human: ensuring robot is standing...")
    bot.stand_up()
    time.sleep(1.5)

    # Reset detection state, mark t0 for "first human seen"
    bridge.reset_first_detection()

    # 360° left/CCW spin (positive degrees)
    # Rate 0.6 rad/s ≈ 10 s full turn — slow enough for YOLOv8 20 fps
    logger.info("seek_human: starting 360° spin, watching for humans...")
    accumulated = bot.spin_to_angle(360.0, rate=0.6, timeout=20.0)

    # Give the perception pipeline ~300 ms to flush the last frame
    time.sleep(0.3)

    # Get first human seen during the spin
    first = bridge.get_first_detection()
    best = bridge.snapshot_best()

    # Prefer first, fall back to best, else None
    target = first or best

    if target is None:
        logger.warning("seek_human: no humans detected during spin")
        return {"found": False, "note": "no_human_detected",
                "spin_deg": accumulated}

    angle_offset_deg = target.angle_deg    # from image center, ≈ ±35°
    depth_m = target.depth_m
    logger.info(
        f"seek_human: locked on human at angle={angle_offset_deg:.1f}° "
        f"depth={depth_m:.1f}m conf={target.confidence:.2f}"
    )

    # Step 2: correct yaw toward target
    if abs(angle_offset_deg) > 3.0:
        # angle_offset > 0 means target is to the RIGHT of image center
        # So we need to turn RIGHT to center it → target_deg should be negative
        correction = -angle_offset_deg
        logger.info(f"seek_human: yaw correction {correction:.1f}°")
        bot.spin_to_angle(correction, rate=0.4, timeout=10.0)
        time.sleep(0.3)

    # Step 3: walk toward them — stop when we get within safe distance
    # Use ultrasound (if available) or just walk depth_m - 0.6m forward
    bot.move_forward(0.2)

    walk_deadline = time.time() + 8.0
    stop_dist_m = max(0.6, (depth_m - 0.5) if depth_m > 0 else 2.0)
    walked_m = 0.0
    last_tick = time.time()

    while time.time() < walk_deadline:
        time.sleep(0.1)
        now = time.time()
        dt = now - last_tick
        last_tick = now
        walked_m += 0.2 * dt    # rough estimate

        # Heuristic: stop if we think we've walked far enough
        if walked_m >= stop_dist_m:
            logger.info(f"seek_human: estimated distance reached ({walked_m:.1f}m)")
            break

        # Stop if IMU z-acceleration suggests collision / trip
        st = bot.state
        if st is not None and abs(st.xyz_acc_z) > 20:
            logger.warning("seek_human: strong vertical acceleration — stopping")
            break

    bot.stop_moving()
    logger.info("seek_human: done")

    return {
        "found": True,
        "angle_deg": angle_offset_deg,
        "depth_m": depth_m,
        "spin_deg": accumulated,
        "walked_m": round(walked_m, 1),
        "note": "ok",
    }


def _format_seek_reply(result: dict) -> str:
    """Turn a seek_human_orchestrator result dict into a 1-sentence natural reply."""
    if not result.get("found"):
        return "我转了一圈，没有看到人。" if result.get("spin_deg", 0) > 0 else \
               "我现在还没准备好找人呢。"
    angle = abs(result.get("angle_deg", 0))
    depth = result.get("depth_m", -1)
    walked = result.get("walked_m", 0)
    dir_word = "右边" if result.get("angle_deg", 0) > 0 else "左边"
    depth_word = f"{depth:.1f}米外" if depth > 0 else "不远处"
    return (f"找到了，在我的{dir_word}大约{angle:.0f}°方向，{depth_word}，"
            f"我已经朝那个方向走了{walked:.1f}米。")


async def _process_text(user_text: str, stt: STTEngine, tts: TTSEngine,
                         llm: LLMEngine, bot: Lite3Controller, ws: WebSocket):
    """Run user text through LLM → robot action → TTS → send results."""
    try:
        # 1. LLM chat + action extraction
        reply, action = llm.chat_with_search(user_text, search_fn=_web_search)

        # 2. Execute robot action
        clean_reply = _strip_action_block(reply)

        if action and action.get("action") == "seek_human":
            # Long-running orchestrator — runs blocking, but we offload
            # to a thread so the asyncio event loop stays alive.
            bridge = get_engines()[4]
            await ws.send_json({"type": "action", "name": "seek_human",
                                "status": "started",
                                "detail": "spinning 360° while watching for humans..."})
            try:
                seek_result = await asyncio.to_thread(
                    seek_human_orchestrator, bot, bridge
                )
                clean_reply = _format_seek_reply(seek_result)
            except Exception as e:
                logger.error(f"seek_human orchestrator failed: {e}")
                clean_reply = "我在找人的时候出了点问题，让我停一下。"

        elif action and action.get("action") != "no_action":
            execute_action(action, bot)

        # 3. Send the plain sentence (no action JSON)
        await ws.send_json({"type": "llm", "reply": clean_reply})

        # 4. Synthesize TTS and send as base64 WAV
        if clean_reply.strip():
            wav_bytes = tts.synthesize(clean_reply)
            if wav_bytes:
                await ws.send_json({
                    "type": "tts",
                    "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
                    "sample_rate": tts.sample_rate,
                })

    except Exception as e:
        logger.error(f"Text processing failed: {e}")
        await ws.send_json({"type": "error", "message": str(e)})


def _web_search(query: str):
    """Web search used when the model asks for one (needs internet)."""
    from web_search import search
    return search(query, limit=5)


def _strip_action_block(text: str) -> str:
    """Remove ALL <|ACTION_JSON|>...<|END_ACTION|> blocks before TTS."""
    import re
    result = text
    # Strip ALL occurrences (greedy non-matching between markers)
    while True:
        new = re.sub(r"<\|ACTION_JSON\|>.*?<\|END_ACTION\|>", "", result, flags=re.DOTALL)
        new = re.sub(r"<\|SEARCH\|>.*?<\|END_SEARCH\|>", "", new, flags=re.DOTALL)
        if new == result:
            break
        result = new
    return result.strip()


# ============================================================
# Startup event
# ============================================================

@app.on_event("startup")
async def startup():
    logger.info("=" * 60)
    logger.info("  Lite3 AI Voice Server starting...")
    logger.info(f"  UI (text):  http://0.0.0.0:{config.SERVER_PORT}/")
    if _tls_ready():
        logger.info(f"  UI (voice): https://0.0.0.0:{config.SERVER_SECURE_PORT}/")
    else:
        logger.warning("  ⚠️  No TLS cert — microphone will be unavailable.")
        logger.warning("     Run ./make_cert.sh for voice input.")
    logger.info("  Loading engines (STT, TTS, LLM, Robot)...")
    logger.info("=" * 60)
    try:
        stt, tts, llm, bot, bridge = get_engines()

        # One state reader for the whole process (not per WebSocket client)
        bot.start_state_listener()

        # 20 Hz velocity thread — REQUIRED for ALL movement commands
        # (move_forward, turn_left, etc.). Without it, set_velocity() only
        # updates _target_vel in memory and never sends UDP packets.
        bot.start_velocity_thread()

        # Start perception bridge (UDP human-detection listener).
        # Safe to start even when perception host is unreachable — it
        # just listens and times out; no detections, graceful degrade.
        bridge.start()

        # Clear anything a previous (killed) run left behind on the robot
        logger.debug("Resetting robot state (stop action + zero velocity)...")
        bot.stop_moving()                       # zero out any stale velocity setpoint
        r = bot.reset_state()
        logger.debug(
            f"Robot reset — basic_state={r['basic_state']} "
            f"voice_control={r['voice_control']} state_age={r['state_age']}s"
        )

        # Prefill the system prompt so the first user turn is not 15-25 s
        llm.warmup()

        logger.info("✅ All engines loaded successfully")
    except Exception as e:
        logger.error(f"⚠️  Startup issue (continuing): {e}")


def _tls_ready() -> bool:
    certs = Path(__file__).parent / "certs"
    return (certs / "server.key").exists() and (certs / "server.crt").exists()


def _serve():
    """Run two listeners: plain HTTP (8000) + HTTPS (8443).

    Uses a single uvicorn.Server with multiple Configs via asyncio.create_task.
    The previous asyncio.gather approach caused both servers to shut down
    immediately after startup — each s.serve() appears to finish before the
    others properly bind their sockets when run under gather.
    """
    import uvicorn

    certs = Path(__file__).parent / "certs"

    def _make_http():
        return uvicorn.Server(uvicorn.Config(
            app, host=config.SERVER_HOST, port=config.SERVER_PORT,
            log_level="info",
        ))

    def _make_https():
        return uvicorn.Server(uvicorn.Config(
            app, host=config.SERVER_HOST, port=config.SERVER_SECURE_PORT,
            ssl_keyfile=str(certs / "server.key"),
            ssl_certfile=str(certs / "server.crt"),
            log_level="info",
            lifespan="off",      # engines already started by the HTTP listener
        ))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        http = _make_http()
        tasks = [http.serve()]
        if _tls_ready():
            # HTTPS server only starts AFTER the HTTP server's lifespan has
            # finished — the engines (STT/LLM/bot) are created there.
            # We use a wrapper that waits a few seconds for HTTP to bind.
            async def serve_https_later():
                await asyncio.sleep(3.0)
                await _make_https().serve()
            tasks.append(serve_https_later())
        loop.run_until_complete(asyncio.gather(*tasks))
    finally:
        loop.close()


if __name__ == "__main__":
    _serve()
