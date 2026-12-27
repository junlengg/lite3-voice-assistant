"""
Text-to-Speech engine — Piper (offline, excellent Chinese voices).

Piper 1.8.0: loads pre-downloaded .onnx voice files.
Download voices via download_piper.py (HF mirror).

Usage:
    tts = TTSEngine()
    audio_bytes = tts.synthesize("你好，我是 Lite3 机器人。")
"""
import io
import wave
import numpy as np
from pathlib import Path
from typing import Optional
import logging

from piper import PiperVoice

import config

logger = logging.getLogger(__name__)


class TTSEngine:
    """Offline TTS using Piper — zh_CN-xiaqing (natural Chinese female voice)."""

    def __init__(self, voice_name: str = config.TTS_MODEL_NAME):
        voice_dir = config.MODEL_DIR / "piper"
        model_path = voice_dir / f"{voice_name}.onnx"
        config_path = voice_dir / f"{voice_name}.onnx.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at {model_path}. "
                f"Run download_piper.py first."
            )

        logger.info(f"Loading Piper voice '{voice_name}'...")
        self.voice = PiperVoice.load(
            model_path=str(model_path),
            config_path=str(config_path) if config_path.exists() else None,
        )
        self.sample_rate = self.voice.config.sample_rate  # typically 22050 or 44100
        logger.info(f"Piper ready — voice={voice_name}, sample_rate={self.sample_rate}")

    def synthesize(self, text: str) -> bytes:
        """
        Synthesize text to WAV bytes (16-bit PCM, mono, native sample rate).
        Returns bytes suitable for direct browser playback.

        Piper 1.8.0 API: synthesize() returns generator[AudioChunk].
        Each AudioChunk has .audio_int16_bytes, .sample_rate, etc.
        """
        if not text.strip():
            return b""

        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return b""

        # All chunks have the same sample_rate — use first one
        sample_rate = chunks[0].sample_rate
        all_pcm = b"".join(ch.audio_int16_bytes for ch in chunks)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)  # 16-bit
            wav.setframerate(sample_rate)
            wav.writeframes(all_pcm)

        logger.info(f"TTS synthesized {len(text)} chars → {len(buf.getvalue())} bytes WAV ({sample_rate} Hz)")
        return buf.getvalue()

    def save(self, text: str, path: str):
        """Save synthesized audio to a WAV file."""
        data = self.synthesize(text)
        Path(path).write_bytes(data)
        logger.info(f"Saved: {path}")
