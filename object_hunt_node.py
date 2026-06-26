#!/usr/bin/env python3
"""
Assignment 4 - The Great Object Hunt
ERC IIT Bombay | Session-4: Sensors & Perception
Author : Badavath Bhupathi  |  Roll No : 24B4218

Pipeline:  SEARCH → DETECT → TRACK → APPROACH → COMPLETE

Stages implemented
  Stage 1  – Choose the Target          (terminal input via a daemon thread)
  Stage 2  – Teach the Robot Distance   (depth camera median filter)
  Stage 3  – The Search Begins          (slow in-place rotation when target absent)
  Stage 5  – Begin the Hunt             (proportional angular + constant linear cmd_vel)
  Stage 6  – Mission Completion         (stop + zero-vel publish when close enough)
  Bonus 1  – Smarter Distance Estimation (5×5 median window around object centre)
  Bonus 2  – Mission Control Dashboard  (OpenCV overlay on every frame)
  Bonus 3  – Continuous Assistant Mode  (auto-reset after mission complete)
"""

import threading
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from ultralytics import YOLO

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

# ──────────────────────────────────────────────────────────────────────────────
#  Tuneable constants
# ──────────────────────────────────────────────────────────────────────────────
STOP_DISTANCE_M   = 0.6    # mission complete when closer than this (metres)
LINEAR_SPEED      = 0.18   # m/s forward speed while approaching
ANGULAR_KP        = 0.004  # proportional gain  (pixels → rad/s)
SEARCH_TURN_SPEED = 0.35   # rad/s during rotation search
MIN_CONFIDENCE    = 0.45   # YOLO confidence threshold
DEPTH_HALF_WIN    = 2      # half-size of median window → window = (2*2+1)² = 25 px
MAX_DEPTH_M       = 8.0    # ignore depth readings beyond this


class ObjectHuntNode(Node):

    def __init__(self):
        super().__init__('object_hunt_node')

        # ── YOLO model ─────────────────────────────────────────────────────
        self.model  = YOLO('yolov8n.pt')
        self.bridge = CvBridge()

        # ── State machine ──────────────────────────────────────────────────
        # Possible states: WAITING | SEARCHING | TRACKING | APPROACHING | DONE
        self.state          = 'WAITING'
        self.target_class   = None        # string  e.g. 'bottle'
        self.current_dist   = None        # float   metres
        self.latest_rgb     = None
        self.latest_depth   = None
        self.mission_count  = 0
        self._lock          = threading.Lock()

        # ── QoS ────────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # ── Subscribers ────────────────────────────────────────────────────
        self.create_subscription(
            Image, '/camera/image_raw',
            self.rgb_callback, sensor_qos)

        self.create_subscription(
            Image, '/camera/depth/image_raw',
            self.depth_callback, sensor_qos)

        # ── Publishers ─────────────────────────────────────────────────────
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.vis_pub     = self.create_publisher(Image, '/object_hunt/debug_image', 10)

        # ── Main loop timer (10 Hz) ─────────────────────────────────────────
        self.create_timer(0.1, self.control_loop)

        # ── Target-input daemon thread ──────────────────────────────────────
        t = threading.Thread(target=self._input_thread, daemon=True)
        t.start()

        self.get_logger().info('Object Hunt Node started. Waiting for target input...')

    # ──────────────────────────────────────────────────────────────────────────
    #  Input thread  (Bonus 3 – runs forever, prompts again after each mission)
    # ──────────────────────────────────────────────────────────────────────────
    def _input_thread(self):
        while rclpy.ok():
            try:
                raw = input('\nEnter target object (e.g. bottle / chair / person): ').strip().lower()
            except EOFError:
                break
            if not raw:
                continue
            with self._lock:
                self.target_class = raw
                self.state        = 'SEARCHING'
                self.current_dist = None
            print(f'\n[HUNT] Searching for: {raw}')

    # ──────────────────────────────────────────────────────────────────────────
    #  Sensor callbacks
    # ──────────────────────────────────────────────────────────────────────────
    def rgb_callback(self, msg: Image):
        try:
            self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().warn(f'RGB bridge error: {e}')

    def depth_callback(self, msg: Image):
        try:
            # 32FC1  (metres) or 16UC1 (millimetres) — handle both
            if msg.encoding == '32FC1':
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
            else:
                raw = self.bridge.imgmsg_to_cv2(msg, '16UC1')
                self.latest_depth = raw.astype(np.float32) / 1000.0
        except Exception as e:
            self.get_logger().warn(f'Depth bridge error: {e}')

    # ──────────────────────────────────────────────────────────────────────────
    #  Bonus 1 – Smarter distance estimation (median over 5×5 window)
    # ──────────────────────────────────────────────────────────────────────────
    def _estimate_distance(self, cx: int, cy: int) -> float | None:
        if self.latest_depth is None:
            return None
        h, w = self.latest_depth.shape[:2]
        r = DEPTH_HALF_WIN
        x1, x2 = max(0, cx - r), min(w, cx + r + 1)
        y1, y2 = max(0, cy - r), min(h, cy + r + 1)
        patch = self.latest_depth[y1:y2, x1:x2]
        valid = patch[(patch > 0.05) & (patch < MAX_DEPTH_M)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    # ──────────────────────────────────────────────────────────────────────────
    #  Publish velocity command
    # ──────────────────────────────────────────────────────────────────────────
    def _publish_vel(self, linear: float, angular: float):
        msg = Twist()
        msg.linear.x  = float(linear)
        msg.angular.z = float(angular)
        self.cmd_vel_pub.publish(msg)

    def _stop(self):
        self._publish_vel(0.0, 0.0)

    # ──────────────────────────────────────────────────────────────────────────
    #  Bonus 2 – Dashboard overlay
    # ──────────────────────────────────────────────────────────────────────────
    def _draw_dashboard(self, frame: np.ndarray, target_box=None,
                        dist: float = None) -> np.ndarray:
        H, W = frame.shape[:2]

        # Semi-transparent dark panel on the right
        overlay = frame.copy()
        panel_x = W - 260
        cv2.rectangle(overlay, (panel_x, 0), (W, 180), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        def put(text, y, color=(220, 220, 220)):
            cv2.putText(frame, text, (panel_x + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

        state_colors = {
            'WAITING':    (180, 180, 180),
            'SEARCHING':  (0,   200, 255),
            'TRACKING':   (0,   255, 100),
            'APPROACHING':(0,   180, 255),
            'DONE':       (0,   255,   0),
        }
        color = state_colors.get(self.state, (255, 255, 255))

        put(f'TARGET : {self.target_class or "---"}', 25)
        put(f'STATUS : {self.state}', 50,  color)
        put(f'DIST   : {f"{dist:.2f} m" if dist else "---"}', 75)
        put(f'MODE   : {"APPROACH" if self.state == "APPROACHING" else self.state}', 100)
        put(f'MISSION: #{self.mission_count}', 125)

        # Draw target bounding box if found
        if target_box is not None:
            x1, y1, x2, y2, conf, label = target_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            tag = f'{label} {conf:.2f}'
            if dist:
                tag += f'  {dist:.2f}m'
            cv2.putText(frame, tag, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            # crosshair at centre
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.drawMarker(frame, (cx, cy), (0, 0, 255),
                           cv2.MARKER_CROSS, 20, 2)
        return frame

    # ──────────────────────────────────────────────────────────────────────────
    #  Main control loop  (10 Hz)
    # ──────────────────────────────────────────────────────────────────────────
    def control_loop(self):
        with self._lock:
            state  = self.state
            target = self.target_class

        if self.latest_rgb is None:
            return

        frame = self.latest_rgb.copy()
        H, W  = frame.shape[:2]
        img_cx = W // 2          # image centre x

        target_box = None        # (x1,y1,x2,y2,conf,label)
        dist       = None

        # ── Run YOLO only when we have a target ────────────────────────────
        if state in ('SEARCHING', 'TRACKING', 'APPROACHING') and target:
            results = self.model(frame, conf=MIN_CONFIDENCE, verbose=False)[0]
            best_conf = -1.0

            for box in results.boxes:
                cls_id = int(box.cls[0])
                label  = self.model.names[cls_id].lower()
                if label != target:
                    # draw non-targets dimly
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (60, 60, 60), 1)
                    continue
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                    target_box = (bx1, by1, bx2, by2, conf, label)

            # ── Stage 2 – Distance estimation ─────────────────────────────
            if target_box is not None:
                cx = (target_box[0] + target_box[2]) // 2
                cy = (target_box[1] + target_box[3]) // 2
                dist = self._estimate_distance(cx, cy)
                with self._lock:
                    self.current_dist = dist

        # ── State machine transitions & actions ────────────────────────────

        if state == 'WAITING':
            self._stop()

        elif state == 'SEARCHING':
            # Stage 3 – rotate slowly until target found
            if target_box is None:
                print('Searching...')
                self._publish_vel(0.0, SEARCH_TURN_SPEED)
                with self._lock:
                    self.state = 'SEARCHING'
            else:
                print('Target Found!')
                with self._lock:
                    self.state = 'TRACKING'

        elif state == 'TRACKING':
            if target_box is None:
                # Lost target → go back to searching
                with self._lock:
                    self.state = 'SEARCHING'
            else:
                # Stage 5 – align heading then approach
                cx = (target_box[0] + target_box[2]) // 2
                error_px = img_cx - cx          # positive → target is left of centre
                angular  = ANGULAR_KP * error_px * 50   # scale to reasonable rad/s

                if dist is not None:
                    print(f'Target Locked  |  Distance: {dist:.2f} m')

                if dist is not None and dist <= STOP_DISTANCE_M:
                    # Stage 6 – mission complete
                    self._stop()
                    with self._lock:
                        self.state       = 'DONE'
                        self.mission_count += 1
                    print('\n' + '='*40)
                    print('Mission Completed')
                    print('Target Reached Successfully')
                    print('='*40)
                else:
                    with self._lock:
                        self.state = 'APPROACHING'
                    self._publish_vel(LINEAR_SPEED, angular)

        elif state == 'APPROACHING':
            if target_box is None:
                self._stop()
                with self._lock:
                    self.state = 'SEARCHING'
            else:
                cx      = (target_box[0] + target_box[2]) // 2
                error_px = img_cx - cx
                angular  = ANGULAR_KP * error_px * 50

                if dist is not None:
                    print(f'Distance: {dist:.2f} m')

                if dist is not None and dist <= STOP_DISTANCE_M:
                    self._stop()
                    with self._lock:
                        self.state       = 'DONE'
                        self.mission_count += 1
                    print('\n' + '='*40)
                    print('Mission Completed')
                    print('Target Reached Successfully')
                    print('='*40)
                else:
                    self._publish_vel(LINEAR_SPEED, angular)

        elif state == 'DONE':
            self._stop()
            # Bonus 3 – continuous mode: input thread will set state back to SEARCHING

        # ── Build & publish debug image (Bonus 2 dashboard) ────────────────
        vis = self._draw_dashboard(frame, target_box, dist)
        try:
            vis_msg = self.bridge.cv2_to_imgmsg(vis, 'bgr8')
            self.vis_pub.publish(vis_msg)
        except Exception:
            pass

        # Optional local display (comment out if running headless)
        try:
            cv2.imshow('Object Hunt – Debug View', vis)
            cv2.waitKey(1)
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = ObjectHuntNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
