#!/usr/bin/env bash
# =====================================================================
#  Generate a self-signed TLS certificate for the Lite3 web UI.
#
#  WHY THIS IS REQUIRED:
#  Android Chrome only exposes navigator.mediaDevices.getUserMedia() in a
#  "secure context". Serving the UI over plain http://192.168.x.x therefore
#  hides the microphone permission prompt completely — the API is simply
#  undefined. HTTPS fixes it, even with a self-signed certificate.
#
#  Safe to re-run: it does nothing if certs/server.crt already exists.
# =====================================================================
set -e
cd "$(dirname "$0")"

CERT_DIR="certs"
KEY="$CERT_DIR/server.key"
CRT="$CERT_DIR/server.crt"

mkdir -p "$CERT_DIR"

# Reuse the existing certificate only if it still covers this machine's IPs.
# (The laptop gets a different IP on the robot hotspot, so it usually won't.)
CUR_IPS=$( { hostname -I 2>/dev/null | tr ' ' '\n'; echo 127.0.0.1; } \
          | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | sort -u || true)
if [ -s "$KEY" ] && [ -s "$CRT" ]; then
    CERT_IPS=$(openssl x509 -in "$CRT" -noout -text 2>/dev/null \
               | grep -A1 'Subject Alternative Name' | tail -1 \
               | grep -oE '[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+' | sort -u || true)
    if [ "$CERT_IPS" = "$CUR_IPS" ]; then
        echo "  ✅ TLS certificate already valid for this network: $CRT"
        exit 0
    fi
    echo "  ↻ Network changed — regenerating certificate for current IPs..."
fi

if ! command -v openssl >/dev/null 2>&1; then
    echo "  ❌ openssl is not installed."
    echo "     Install it once with internet:  sudo apt install -y openssl"
    exit 1
fi

# Collect every local IPv4 so the certificate matches whichever address
# the Android controller happens to use.
IPS=$(hostname -I 2>/dev/null | tr ' ' '\n' \
      | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' \
      | sed 's/^/IP:/' | paste -sd, - || true)

SAN="DNS:localhost,DNS:lite3-voice,IP:127.0.0.1"
[ -n "$IPS" ] && SAN="$SAN,$IPS"

openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 3650 \
    -keyout "$KEY" -out "$CRT" \
    -subj "/C=CN/ST=Zhejiang/L=Hangzhou/O=DEEP Robotics/OU=Lite3/CN=lite3-voice" \
    -addext "subjectAltName=$SAN" \
    -addext "extendedKeyUsage=serverAuth" >/dev/null 2>&1

chmod 600 "$KEY"

echo "  ✅ TLS certificate created"
echo "     cert: $CRT"
echo "     SANs: $SAN"
