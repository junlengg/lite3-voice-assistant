#!/usr/bin/env python3
"""Decisive motion test — run with the SERVER STOPPED.

    Ctrl+C the server first, then:  python3 test_motion.py

It tries each command family separately with a pause between them, so you can
watch which one actually moves the robot:

  A. 0x21010202  Stand/Sit toggle      (physical, official-app button)
  B. 0x21010C0A  voice stand-up        (gated by is_voice_ctrl_enable)
  C. 0x21010D06  Move Mode + 0x21010130 axis forward  (proper velocity path)

Every packet the robot sends back is printed, so we finally see the truth.

Manual §1.2.3.2 says axis commands in Move Mode are Simple (type=0):
  0x21010130 Forward/Backward  [-6553, 6553]  positive = forward
  0x21010131 Left/Right        [-12553, 12553]  positive = right
  0x21010135 Turn              [-9553, 9553]  positive = turn right
Send at >= 20 Hz; robot stops after 250 ms of no packets.
"""
import os
import collections
import socket
import struct
import time

IP = os.environ.get("LITE3_MOTION_IP", "192.0.2.10"); PORT = 43893

HB = 0x21040001
VOICE = 0x21010C0A
STAND_SIT = 0x21010202
MOVE_MODE = 0x21010D06
AXIS_FWD = 0x21010130     # Fixed! Was wrong 0x0140 before the fix

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    sock.bind(("0.0.0.0", 43897))        # where the motion host streams state
    print("bound 43897 (state stream target)")
except OSError:
    sock.bind(("0.0.0.0", 0))
sock.settimeout(0.01)
print(f"local port {sock.getsockname()[1]} -> {IP}:{PORT}\n")

counts = collections.Counter()


def send(code, value=0):
    sock.sendto(struct.pack("<III", code, value, 0), (IP, PORT))


def pump(seconds, hb=True):
    end = time.time() + seconds
    nxt = 0.0
    while time.time() < end:
        if hb and time.time() >= nxt:
            send(HB)
            nxt = time.time() + 0.25
        try:
            data, addr = sock.recvfrom(4096)
            code = struct.unpack_from("<I", data, 0)[0]
            counts[(hex(code), len(data))] += 1
        except socket.timeout:
            pass


def step(title, action, watch=4.0):
    print(f"{title}")
    action()
    pump(watch)
    print("   ...watch the robot\n")


pump(1.0)

# A — physical stand/sit toggle
step("A) 0x21010202  Stand/Sit  ->  robot should sit down or stand up",
     lambda: send(STAND_SIT), watch=6)
step("A2) 0x21010202  again  ->  it should go back",
     lambda: send(STAND_SIT), watch=6)

# B — voice stand-up
def voice():
    send(VOICE, 1)
    pump(4)
    send(VOICE, 0)

step("B) 0x21010C0A value=1  voice stand-up (+ stop)", voice, watch=2)

# C — Move Mode + axis forward (CORRECT velocity path per manual §1.2.3.2)
def forward():
    # Switch to move mode first
    send(MOVE_MODE)
    time.sleep(0.3)
    end = time.time() + 3.0
    while time.time() < end:
        # 0.3 m/s = int(0.3 * 6553) = 1965
        send(AXIS_FWD, 1965)
        send(HB)
        time.sleep(0.05)
    send(AXIS_FWD, 0)       # stop

step("C) 0x21010D06 + 0x21010130 forward 3 s (MOVE MODE, axis int 1965)", forward, watch=2)

print("Packets received from the robot:")
for (code, size), n in counts.most_common():
    print(f"   {code}  {size}B  x{n}")
if not counts:
    print("   NONE — the motion host is not talking to this process at all")
