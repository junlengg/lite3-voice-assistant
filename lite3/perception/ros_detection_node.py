#!/usr/bin/env python3
"""
Human Detection Node — runs on the Jueying Lite3 perception host (Jetson Xavier NX).

Subscribes to RealSense RGB + aligned depth topics, runs YOLOv8n person
detection on every frame, and publishes JSON datagrams over UDP to the
AI voice-assistant laptop.

Deploy path on perception host:
    ROS1:  <robot-ws>/track/src/detection_node.py
    ROS2:  <robot-ws-ros2>/track/src/detection_node.py

Start (ROS1):
    cd <robot-ws>/track/src && python3 detection_node.py \
        --laptop-ip <laptop-ip> --port 43898

Start (ROS2):
    cd <robot-ws-ros2>/track/src && python3 detection_node.py \
        --ros2 --laptop-ip <laptop-ip> --port 43898

Requirements (already installed per perception manual):
    - ros-n-desktop (ROS1 Noetic) OR ros-humble-desktop (ROS2 Humble)
    - ultralytics (YOLOv8) — pip install ultralytics
    - opencv-python — pip install opencv-python
    - pyrealsense2 — pip install pyrealsense2
"""

import argparse
import json
import socket
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("detection")

# ============================================================
# ROS1 / ROS2 compatibility shim
# ============================================================
import sys
ROS2 = "--ros2" in sys.argv
if ROS2:
    import rclpy
    from rclpy.node import Node as RosNode
    from sensor_msgs.msg import Image as RosImage
    from cv_bridge import CvBridge
else:
    import rospy
    from sensor_msgs.msg import Image as RosImage
    from cv_bridge import CvBridge

# YOLOv8 — COCO class 0 = "person"
from ultralytics import YOLO
import cv2
import numpy as np


class DetectionNode:
    def __init__(self, laptop_ip: str, laptop_port: int, camera_fov_h: float = 69.0):
        self.laptop_ip = laptop_ip
        self.laptop_port = laptop_port
        self.camera_fov_h = camera_fov_h  # RealSense D435i horizontal FOV ≈69°
        self.bridge = CvBridge()
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Load YOLOv8n (nano — ~3ms per frame on Xavier NX TensorRT)
        self.model = YOLO("yolov8n.pt")
        # Run with half precision + TensorRT if available
        try:
            self.model.fuse()
        except Exception:
            pass

        self.latest_depth = None
        self.last_sent = 0.0
        self.min_interval = 0.1   # max 10 Hz detections

        log.info(f"UDP target: {laptop_ip}:{laptop_port}")
        log.info(f"FOV: {camera_fov_h}°, YOLO: yolov8n.pt")

    # ------------------------- ROS1 vs ROS2 entry points -------------------------

    def run(self):
        if ROS2:
            self._run_ros2()
        else:
            self._run_ros1()

    def _run_ros1(self):
        rospy.init_node("human_detection", anonymous=False)
        rospy.Subscriber("/camera/color/image_raw",   RosImage, self._rgb_cb)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", RosImage, self._depth_cb)
        log.info("ROS1 node started — waiting for /camera/color/image_raw...")
        rospy.spin()

    def _run_ros2(self):
        rclpy.init()
        node = rclpy.create_node("human_detection")
        node.create_subscription(RosImage, "/camera/color/image_raw", self._rgb_cb, 10)
        node.create_subscription(RosImage, "/camera/aligned_depth_to_color/image_raw", self._depth_cb, 10)
        log.info("ROS2 node started — waiting for /camera/color/image_raw...")
        rclpy.spin(node)

    # ------------------------- Callbacks -------------------------

    def _rgb_cb(self, msg):
        t = time.time()
        if t - self.last_sent < self.min_interval:
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            log.warning(f"cv_bridge rgb error: {e}")
            return

        self._process(bgr, self.latest_depth, msg.width, msg.height)
        self.last_sent = t

    def _depth_cb(self, msg):
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            log.warning(f"cv_bridge depth error: {e}")

    # ------------------------- Detection pipeline -------------------------

    def _process(self, bgr: np.ndarray, depth: np.ndarray, width: int, height: int):
        results = self.model.predict(bgr, verbose=False, conf=0.3, imgsz=640)
        if not results or len(results[0].boxes) == 0:
            return

        # Pick the person whose bbox center is closest to image center
        cx_img = width / 2.0
        cy_img = height / 2.0
        best = None
        best_score = float("inf")  # lower = closer to center

        for box in results[0].boxes:
            if int(box.cls[0]) != 0:       # class 0 = person
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bcx = (x1 + x2) / 2.0
            bcy = (y1 + y2) / 2.0
            dist_from_center = abs(bcx - cx_img)  # horizontal distance from center
            if dist_from_center < best_score:
                best_score = dist_from_center
                best = (bcx, bcy, x1, y1, x2, y2, float(box.conf[0]))

        if best is None:
            return

        bcx, bcy, x1, y1, x2, y2, conf = best

        # Angle offset in degrees from camera center
        angle = (bcx - cx_img) / cx_img * (self.camera_fov_h / 2.0)

        # Depth — median of depth values inside the bbox, in meters
        depth_m = -1.0
        if depth is not None:
            h, w = depth.shape
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            region = depth[y1c:y2c, x1c:x2c]
            if region.size > 0:
                vals = region[region > 0]      # filter out zeros (invalid depth)
                if vals.size > 0:
                    depth_m = float(np.median(vals) / 1000.0)  # RealSense depth is in mm

        # Send over UDP
        payload = json.dumps({
            "t": time.time(),
            "angle": round(angle, 2),
            "depth": round(depth_m, 2),
            "conf": round(conf, 3),
        }).encode("utf-8")

        try:
            self.udp.sendto(payload, (self.laptop_ip, self.laptop_port))
        except Exception as e:
            log.debug(f"UDP send failed: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laptop-ip", required=True, help="AI assistant laptop IP, e.g. <laptop-ip>")
    ap.add_argument("--port", type=int, default=43898, help="UDP port on laptop (match PERCEPTION_BRIDGE_PORT)")
    ap.add_argument("--fov", type=float, default=69.0, help="horizontal FOV of RealSense D435i")
    args = ap.parse_args()

    # Accept --ros2 flag anywhere in argv
    node = DetectionNode(args.laptop_ip, args.port, args.fov)
    node.run()
