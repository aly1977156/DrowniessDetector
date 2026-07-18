"""
Real-Time Drowsiness Detection
-------------------------------
Detects:
  1. Eye closure (drowsiness)   -> Eye Aspect Ratio (EAR)
  2. Yawning                   -> Mouth Aspect Ratio (MAR)
  3. Looking away / distraction -> Head pose estimation

Runs on any webcam. No dataset or training required for this baseline
(it's a classical, threshold-based computer-vision approach using
MediaPipe Face Mesh landmarks). This is meant to be Baseline Model #1
in your paper; Baseline Model #2 is a trained CNN (see cnn_train.py
if you want a learned-model comparison).

Controls:
  q  - quit
  r  - reset counters
  c  - calibrate thresholds using your current (awake, eyes-open) face
"""

import time
import math
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

try:
    import simpleaudio as sa
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


# --------------------------------------------------------------------------
# Landmark indices (MediaPipe Face Mesh, 468-point model)
# --------------------------------------------------------------------------
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 39, 181, 0, 17, 269, 405]  # left, right, top(3), bottom(3)
MOUTH_TOP = [13]
MOUTH_BOTTOM = [14]
MOUTH_LEFT = [78]
MOUTH_RIGHT = [308]

# Points used for head-pose (solvePnP): nose tip, chin, eye corners, mouth corners
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

# --------------------------------------------------------------------------
# Default thresholds (tune with 'c' calibration, or edit here)
# --------------------------------------------------------------------------
EAR_THRESHOLD = 0.21          # below this = eyes closed
EAR_CONSEC_FRAMES = 15        # ~0.5s at 30fps -> drowsy alert
MAR_THRESHOLD = 0.6           # above this = yawning
MAR_CONSEC_FRAMES = 15
YAW_THRESHOLD_DEG = 25        # looking away if head yaw exceeds this
LOOK_AWAY_CONSEC_FRAMES = 30  # ~1s


def euclidean(p1, p2):
    return math.dist(p1, p2)


def eye_aspect_ratio(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks, w, h):
    top = (landmarks[MOUTH_TOP[0]].x * w, landmarks[MOUTH_TOP[0]].y * h)
    bottom = (landmarks[MOUTH_BOTTOM[0]].x * w, landmarks[MOUTH_BOTTOM[0]].y * h)
    left = (landmarks[MOUTH_LEFT[0]].x * w, landmarks[MOUTH_LEFT[0]].y * h)
    right = (landmarks[MOUTH_RIGHT[0]].x * w, landmarks[MOUTH_RIGHT[0]].y * h)
    vertical = euclidean(top, bottom)
    horizontal = euclidean(left, right)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def estimate_head_pose(landmarks, w, h):
    """Returns (yaw, pitch, roll) in degrees using solvePnP."""
    image_points = np.array(
        [(landmarks[i].x * w, landmarks[i].y * h) for i in POSE_LANDMARKS],
        dtype=np.float64,
    )

    # Generic 3D face model points (mm), roughly matched to POSE_LANDMARKS order
    model_points = np.array([
        (0.0, 0.0, 0.0),        # nose tip
        (0.0, -63.6, -12.5),    # chin
        (-43.3, 32.7, -26.0),   # left eye outer corner
        (43.3, 32.7, -26.0),    # right eye outer corner
        (-28.9, -28.9, -24.1),  # left mouth corner
        (28.9, -28.9, -24.1),   # right mouth corner
    ])

    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vec, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    proj_matrix = np.hstack((rotation_mat, np.zeros((3, 1))))
    euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]
    pitch, yaw, roll = [float(a) for a in euler_angles]
    return yaw, pitch, roll


def play_alarm():
    if not AUDIO_AVAILABLE:
        print("\a")  # terminal bell fallback
        return
    try:
        freq, duration, sample_rate = 1000, 0.6, 44100
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        tone = np.sin(freq * t * 2 * np.pi)
        audio = (tone * 32767 / np.max(np.abs(tone))).astype(np.int16)
        sa.play_buffer(audio, 1, 2, sample_rate)
    except Exception:
        print("\a")


class DrowsinessDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.eye_closed_frames = 0
        self.yawn_frames = 0
        self.look_away_frames = 0

        self.drowsy_events = 0
        self.yawn_events = 0
        self.look_away_events = 0

        self.ear_history = deque(maxlen=30)
        self.last_alarm_time = 0
        self.alarm_cooldown = 2.0

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        status = "No face detected"
        color = (0, 0, 255)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0
            self.ear_history.append(ear)

            mar = mouth_aspect_ratio(landmarks, w, h)
            yaw, pitch, roll = estimate_head_pose(landmarks, w, h)

            # --- Eye closure logic ---
            if ear < EAR_THRESHOLD:
                self.eye_closed_frames += 1
            else:
                self.eye_closed_frames = 0

            # --- Yawn logic ---
            if mar > MAR_THRESHOLD:
                self.yawn_frames += 1
            else:
                if self.yawn_frames >= MAR_CONSEC_FRAMES:
                    self.yawn_events += 1
                self.yawn_frames = 0

            # --- Look-away logic ---
            if abs(yaw) > YAW_THRESHOLD_DEG:
                self.look_away_frames += 1
            else:
                if self.look_away_frames >= LOOK_AWAY_CONSEC_FRAMES:
                    self.look_away_events += 1
                self.look_away_frames = 0

            alerts = []
            if self.eye_closed_frames >= EAR_CONSEC_FRAMES:
                alerts.append("DROWSY (eyes closed)")
                self.drowsy_events += 1 if self.eye_closed_frames == EAR_CONSEC_FRAMES else 0
            if self.yawn_frames >= MAR_CONSEC_FRAMES:
                alerts.append("YAWNING")
            if self.look_away_frames >= LOOK_AWAY_CONSEC_FRAMES:
                alerts.append("LOOKING AWAY")

            if alerts:
                status = " | ".join(alerts)
                color = (0, 0, 255)
                now = time.time()
                if now - self.last_alarm_time > self.alarm_cooldown:
                    play_alarm()
                    self.last_alarm_time = now
            else:
                status = "Alert / Awake"
                color = (0, 200, 0)

            self._draw_landmarks(frame, landmarks, w, h)
            self._draw_hud(frame, ear, mar, yaw, status, color)
        else:
            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2)

        return frame

    def _draw_landmarks(self, frame, landmarks, w, h):
        for idx in LEFT_EYE + RIGHT_EYE:
            x, y = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
            cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
        for idx in [MOUTH_TOP[0], MOUTH_BOTTOM[0], MOUTH_LEFT[0], MOUTH_RIGHT[0]]:
            x, y = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
            cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

    def _draw_hud(self, frame, ear, mar, yaw, status, color):
        cv2.putText(frame, f"EAR: {ear:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Yaw: {yaw:.1f} deg", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status, (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(
            frame,
            f"Drowsy:{self.drowsy_events}  Yawns:{self.yawn_events}  LookAway:{self.look_away_events}",
            (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (200, 200, 200), 1,
        )

    def reset_counters(self):
        self.eye_closed_frames = 0
        self.yawn_frames = 0
        self.look_away_frames = 0
        self.drowsy_events = 0
        self.yawn_events = 0
        self.look_away_events = 0

    def close(self):
        self.face_mesh.close()


def calibrate(cap, detector, seconds=3):
    """Sample EAR while the user's eyes are open/normal to auto-set threshold."""
    global EAR_THRESHOLD
    print(f"Calibrating for {seconds}s... keep your eyes open and look at the camera.")
    samples = []
    start = time.time()
    while time.time() - start < seconds:
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.face_mesh.process(rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            samples.append((left_ear + right_ear) / 2.0)
        cv2.putText(frame, "Calibrating...", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Drowsiness Detector", frame)
        cv2.waitKey(1)
    if samples:
        baseline = float(np.mean(samples))
        EAR_THRESHOLD = round(baseline * 0.75, 3)  # 25% below open-eye baseline
        print(f"Calibration done. Baseline EAR={baseline:.3f} -> new threshold={EAR_THRESHOLD}")
    else:
        print("Calibration failed: no face detected.")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam (index 0). Try a different index, e.g. cv2.VideoCapture(1).")
        return

    detector = DrowsinessDetector()
    print("Press 'q' to quit, 'r' to reset counters, 'c' to calibrate EAR threshold.")

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        frame = detector.process_frame(frame)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Drowsiness Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector.reset_counters()
            print("Counters reset.")
        elif key == ord('c'):
            calibrate(cap, detector)

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
