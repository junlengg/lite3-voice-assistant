#!/usr/bin/env python3
"""
Download all AI models — run ONCE with internet access.
Uses hf-mirror.com for China-compatible Hugging Face downloads.

All models are stored in ./models/ (config.MODEL_DIR).
Once downloaded, the full pipeline runs fully offline — even when the laptop
is connected only to the robot's WiFi hotspot (no internet).
"""
import os
import sys
from pathlib import Path

# China-compatible Hugging Face mirror — must be set BEFORE any HF imports
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import config

models_dir = config.MODEL_DIR
models_dir.mkdir(parents=True, exist_ok=True)
print(f"Models directory: {models_dir}")
print(f"HF mirror: {os.environ['HF_ENDPOINT']}\n")

# ---------------------------------------------------------------------
# 1. Llama 3.2 3B Instruct Q4_K_M GGUF — ~2 GB
# ---------------------------------------------------------------------
print("=" * 60)
print("  [1/3] Downloading Llama 3.2 3B Instruct Q4_K_M (GGUF)...")
print("=" * 60)

llm_file = models_dir / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
llm_repo = "bartowski/Llama-3.2-3B-Instruct-GGUF"
llm_filename = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"

if llm_file.exists() and llm_file.stat().st_size > 1_000_000_000:
    print(f"  ✅ Already exists ({llm_file.stat().st_size / 1024**3:.1f} GB)")
else:
    from huggingface_hub import hf_hub_download
    print(f"  Downloading from {llm_repo} / {llm_filename}...")
    path = hf_hub_download(
        repo_id=llm_repo,
        filename=llm_filename,
        local_dir=str(models_dir),
        local_dir_use_symlinks=False,
    )
    # Ensure it's at the expected path
    final = models_dir / llm_filename
    if Path(path).resolve() != final.resolve():
        Path(path).rename(final)
    print(f"  ✅ Downloaded to {final}")

# ---------------------------------------------------------------------
# 2. Whisper STT model — faster-whisper downloads automatically on first use
#    but we pre-download here to warm the cache
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("  [2/3] Pre-downloading Whisper 'small' STT model...")
print("=" * 60)

from faster_whisper import WhisperModel

# This triggers the download and caches to ~/.cache/huggingface
print(f"  Loading Whisper '{config.STT_MODEL_SIZE}' int8...")
model = WhisperModel(
    config.STT_MODEL_SIZE,
    device="cpu",
    compute_type="int8",
)
print(f"  ✅ Whisper ready")

# ---------------------------------------------------------------------
# 3. Piper TTS — handled by download_piper.py
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("  [3/3] Piper Chinese TTS model")
print("=" * 60)
print("  Piper voices are downloaded by the dedicated script:")
print("      python3 download_piper.py")
print("  (PiperVoice.load() cannot download voices by name.)")

# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------
print("\n" + "=" * 60)
print("  ALL MODELS READY")
print("=" * 60)
print(f"\n  Llama 3.2 3B  : {llm_file.stat().st_size / 1024**3:.1f} GB")
print(f"  Whisper STT   : cached (faster-whisper, CPU int8)")
print(f"  Piper TTS     : {voice_name} (Chinese)")

total = sum(p.stat().st_size for p in models_dir.rglob("*") if p.is_file())
print(f"\n  Total on-disk : {total / 1024**3:.1f} GB")
print("\n  ✅ You can now disconnect from the internet and connect to robot WiFi.")
