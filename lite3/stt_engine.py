"""
Speech-to-Text engine — faster-whisper (offline, CPU, small model).

Usage:
    stt = STTEngine()
    text = stt.transcribe("/path/to/audio.wav")
    text = stt.transcribe_bytes(raw_pcm_float32, sample_rate=16000)
"""
import io
import numpy as np
from typing import Optional, Tuple
import logging

from faster_whisper import WhisperModel

import config

logger = logging.getLogger(__name__)


class STTEngine:
    """Offline STT using faster-whisper on CPU."""

    def __init__(self, model_size: str = config.STT_MODEL_SIZE, language: str = config.STT_LANGUAGE):
        logger.info(f"Loading Whisper '{model_size}' (CPU, int8)...")
        # local_files_only avoids a metadata request to huggingface.co, which
        # blocks forever when the laptop is on the robot WiFi (no internet).
        try:
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8",
                                      local_files_only=True)
        except Exception as e:
            logger.warning(f"Whisper not in local cache ({e}) — downloading once...")
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.language = language
        logger.info(f"Whisper ready — primary language: {language}")

    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file (any format ffmpeg supports)."""
        segments, info = self.model.transcribe(
            audio_path,
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected_lang = info.language
        logger.info(f"STT [{detected_lang}] → '{text}'")
        return text

    def transcribe_audio_bytes(self, audio_bytes: bytes, mime_type: str = "webm") -> str:
        """
        Transcribe audio bytes from the browser mic.
        faster-whisper uses av/ffmpeg internally, so it handles WebM, Opus, OGG, etc.
        Wraps bytes in BytesIO so av can seek/decode.
        """
        audio_stream = io.BytesIO(audio_bytes)
        segments, info = self.model.transcribe(
            audio_stream,
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected_lang = info.language
        logger.info(f"STT [{detected_lang}] ({mime_type}, {len(audio_bytes)} bytes) → '{text}'")
        return text

    def transcribe_pcm(self, pcm_data: bytes, sample_rate: int = 16000) -> str:
        """
        Transcribe raw PCM audio bytes from the browser mic.
        Expects 16-bit signed mono PCM at sample_rate Hz.
        """
        audio = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected_lang = info.language
        logger.info(f"STT [{detected_lang}] → '{text}'")
        return text
