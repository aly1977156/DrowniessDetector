"""
AI-Powered Driver Drowsiness & Distraction Detection
------------------------------------------------------
Real-time detection using:
  1. Eye Aspect Ratio (EAR)  -> detects eye closure / drowsiness
  2. Mouth Aspect Ratio (MAR) -> detects yawning
  3. Head Pose Estimation     -> detects distraction (looking away)

Uses MediaPipe Face Mesh (468 landmarks) - no GPU needed, runs on a laptop webcam.

Run:
    python drowsiness_detector.py
Press 'q' to quit.
"""

import cv2
import time
import numpy as np
import mediapipe as mp
from scipy.spatial import distance as dist
import threading
import winsound


# ---------------------------------------------------------------------------
# CONFIG - tune these thresholds during testing with your own webcam/team
# ---------------------------------------------------------------------------
EAR_THRESHOLD = 0.08        # below this = eyes considered closed
EAR_CONSEC_FRAMES = 25        # consecutive frames below threshold = drowsy alert
MAR_THRESHOLD = 0.45           # above this = yawning
HEAD_YAW_THRESHOLD = 60       # degrees; beyond this = looking away (distraction)
ALERT_COOLDOWN_SEC = 10        # avoid alert spamming
WINDOW_SEC = 20

YAWN_LIMIT = 4
EYE_CLOSURE_LIMIT = 3

YAWN_COOLDOWN = 2

# ---------------------------------------------------------------------------
# Landmark indices for MediaPipe Face Mesh (468-point model)
# ---------------------------------------------------------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308 # simplified mouth ring

# 3D model points for head pose (approx, generic face model)
FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye left corner
    (225.0, 170.0, -135.0),   # Right eye right corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0)   # Right mouth corner
], dtype=np.float64)

# Corresponding MediaPipe landmark indices
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(landmarks, w, h):

    top = np.array([
        landmarks[MOUTH_TOP].x * w,
        landmarks[MOUTH_TOP].y * h
    ])

    bottom = np.array([
        landmarks[MOUTH_BOTTOM].x * w,
        landmarks[MOUTH_BOTTOM].y * h
    ])

    left = np.array([
        landmarks[MOUTH_LEFT].x * w,
        landmarks[MOUTH_LEFT].y * h
    ])

    right = np.array([
        landmarks[MOUTH_RIGHT].x * w,
        landmarks[MOUTH_RIGHT].y * h
    ])

    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)

    return vertical / horizontal


def get_head_pose(landmarks, w, h):
    image_points = np.array(
        [(landmarks[i].x * w, landmarks[i].y * h) for i in POSE_LANDMARKS],
        dtype=np.float64
    )
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype=np.float64
    )
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vec, _ = cv2.solvePnP(
        FACE_3D_MODEL, image_points, camera_matrix, dist_coeffs
    )
    rmat, _ = cv2.Rodrigues(rotation_vec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles
    return pitch, yaw, roll


def play_alert(message="Wake up!"):
    """Non-blocking Windows beep alert."""
    print(f"[ALERT] {message}")

    def _beep():
        for _ in range(2):
            winsound.Beep(1200, 500)  # 1200 Hz, 500 ms
            time.sleep(0.2)  

    threading.Thread(target=_beep, daemon=True).start()


def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    ear_counter = 0
    last_alert_time = 0
    drowsy_events = [] 
    yawn_events = []
    eye_events = []
    yawn_frames = 0

    last_yawn_time = 0 # log for dashboard/report
    
    yawn_active = False
    eye_closed_event = False
    ear_history = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status = "Normal"
        color = (0, 255, 0)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0
            ear_history.append(ear)

            if len(ear_history) > 5:
                ear_history.pop(0)

            ear = sum(ear_history) / len(ear_history)
            mar = mouth_aspect_ratio(landmarks, w, h)
            print(f"EAR={ear:.2f} MAR={mar:.2f} Counter={ear_counter}")

            try:
                pitch, yaw, roll = get_head_pose(landmarks, w, h)
            except Exception:
                pitch, yaw, roll = 0, 0, 0

            now = time.time()


            if ear < EAR_THRESHOLD:
                ear_counter += 1
                status = "Eyes closed"
                color = (0, 165, 255)
                if ear_counter >= EAR_CONSEC_FRAMES and not eye_closed_event:
                    eye_events.append(now)
                    eye_closed_event = True
            else:
                ear_counter = 0
                eye_closed_event = False

            if mar > MAR_THRESHOLD:
                yawn_frames += 1

                status = "Yawning detected"
                color = (0, 165, 255)

                if yawn_frames >= 10 and not yawn_active:
                    yawn_events.append(now)
                    yawn_active = True

            else:
                yawn_frames = 0
                yawn_active = False
            yawn_events = [t for t in yawn_events if now - t <= WINDOW_SEC]
            eye_events = [t for t in eye_events if now - t <= WINDOW_SEC]
            if (
                 len(yawn_events) >= YAWN_LIMIT
                or len(eye_events) >= EYE_CLOSURE_LIMIT
                or (len(yawn_events) + len(eye_events)) >=5 
                ):
                status = "DROWSINESS DETECTED BEWARE!"
                color = (0, 0, 255)
                if now - last_alert_time > ALERT_COOLDOWN_SEC:
                    play_alert(
                        f"WARNING! {len(yawn_events)} yawns and "
                        f"{len(eye_events)} eye closures in less than {WINDOW_SEC} seconds!"
                    )
                    last_alert_time = now


            if abs(yaw) > HEAD_YAW_THRESHOLD:
                status = "DISTRACTED - Looking away from road!"
                color = (255, 0, 0)
                if now - last_alert_time > ALERT_COOLDOWN_SEC:
                    play_alert("Distraction detected - eyes on the road!")
                    last_alert_time = now
                    drowsy_events.append({"time": now, "type": "distraction"})

            cv2.putText(frame, f"EAR: {ear:.2f}  MAR: {mar:.2f}  Yaw: {yaw:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            status = "No face detected"
            color = (128, 128, 128)

        cv2.putText(frame, status, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)
        cv2.imshow("Driver Drowsiness & Distraction Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # simple event log for your report / dashboard
    print(f"\nTotal alert events this session: {len(drowsy_events)}")
    for e in drowsy_events:
        print(e)


if __name__ == "__main__":
    main()
