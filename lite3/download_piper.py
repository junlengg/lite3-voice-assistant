#!/usr/bin/env python3
"""
Fix Piper download — piper-tts 1.8.0 requires manual voice file download.
Voices hosted on: https://huggingface.co/rhasspy/piper-voices
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import hf_hub_download
from pathlib import Path
import config

piper_dir = config.MODEL_DIR / "piper"
piper_dir.mkdir(parents=True, exist_ok=True)

repo = "rhasspy/piper-voices"
lang = "zh"
name = "zh_CN-xiaqing"   # natural Chinese female voice
variant = "medium"

# Download the .onnx and .onnx.json files
for ext in [".onnx", ".onnx.json"]:
    filename = f"{lang}/{lang}_CN/{name}/{variant}/{name}{ext}"
    local = piper_dir / f"{name}{ext}"
    if local.exists():
        print(f"✅ {local.name} already exists")
        continue
    print(f"Downloading {filename}...")
    path = hf_hub_download(
        repo_id=repo,
        filename=filename,
        local_dir=str(piper_dir),
        local_dir_use_symlinks=False,
    )
    # Move to expected location
    final = piper_dir / f"{name}{ext}"
    src = Path(path)
    if src != final:
        src.rename(final)
    print(f"  ✅ → {final}")

print(f"\n✅ Piper voice ready at {piper_dir}/")
