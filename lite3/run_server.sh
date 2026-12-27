#!/bin/bash
# =====================================================================
#  Lite3 AI Voice Assistant — Quick Start
# =====================================================================
# Step 1: Run ONCE with internet to download models.
# Step 2: Connect laptop to Lite3's WiFi hotspot.
# Step 3: Start the server, then open web UI on Android controller.

set -e
cd "$(dirname "$0")"

# MANDATORY on the robot WiFi (no internet): huggingface_hub otherwise makes a
# metadata request to huggingface.co at startup and blocks forever, so the
# server never binds and the UI never connects.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "======================================"
echo "  Lite3 AI Voice Assistant Server"
echo "======================================"

# Auto-detect laptop LAN IP so user knows what to type on Android
LAPTOP_IP=$(hostname -I 2>/dev/null | awk '{print $1}')
if [ -z "$LAPTOP_IP" ]; then
    LAPTOP_IP="YOUR_LAPTOP_IP"
fi

echo ""
echo "  Text UI:   http://${LAPTOP_IP}:8000/"
echo "  Voice UI:  https://${LAPTOP_IP}:8443/   (accept the cert warning once)"
echo ""
echo "  (Make sure both laptop and Android are on the LITE3 robot WiFi)"
echo ""

# Check if models exist
if [ ! -f "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf" ]; then
    echo "⚠️  LLM model not found! Run: python3 download_models.py"
fi
if [ ! -f "models/piper/zh_CN-huayan-medium.onnx" ]; then
    echo "⚠️  Piper TTS model not found! Run: python3 download_piper.py"
fi

# Refuse to start if a previous instance still holds the ports
for p in 8000 8443; do
    if ss -ltn 2>/dev/null | grep -q ":$p "; then
        echo "❌ Port $p is already in use — a previous server is still running."
        echo "   Stop it with:  pkill -f server.py"
        exit 1
    fi
done

# Creates certs/ so the HTTPS listener (and therefore the microphone) can start
./make_cert.sh

echo "Starting server (STT takes ~30-60s to load first time)..."
echo ""

exec python3 server.py
