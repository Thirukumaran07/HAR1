import cv2
import numpy as np
import mediapipe as mp
import os
import time
from collections import deque

# ==============================
# CONFIG
# ==============================
OUTPUT_DIR = "dataset"
SEQUENCE_LENGTH = 30   # frames per clip (2 seconds at ~15 fps)
FPS = 15
# ==============================

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(results):
    """Return 33 pose landmarks × (x,y,z,visibility)."""
    if results.pose_landmarks is None:
        return np.zeros(33*4, dtype=np.float32)
    kp = []
    for lm in results.pose_landmarks.landmark:
        kp.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(kp, dtype=np.float32)

def create_label_folder(label):
    path = os.path.join(OUTPUT_DIR, label)
    os.makedirs(path, exist_ok=True)
    return path

def main():
    label = input("Enter activity label (e.g., standing, walking, falling): ").strip()
    save_path = create_label_folder(label)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Camera not available")
        return

    print("\n== Ready to record ==")
    print("Press 'r' to start recording a clip")
    print("Press 'q' to quit\n")

    keypoint_buffer = deque(maxlen=SEQUENCE_LENGTH)

    clip_count = len(os.listdir(save_path))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        keypoints = extract_keypoints(results)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )

        cv2.putText(frame, f"Label: {label}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Recording Dataset", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            print("Recording clip...")
            keypoint_buffer.clear()

            # Record SEQUENCE_LENGTH frames
            for i in range(SEQUENCE_LENGTH):
                ret, frame = cap.read()
                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb)
                kp = extract_keypoints(results)
                keypoint_buffer.append(kp)

                # show progress
                cv2.putText(frame, f"Recording {i+1}/{SEQUENCE_LENGTH}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Recording Dataset", frame)
                cv2.waitKey(1)

            seq = np.array(keypoint_buffer)
            filename = os.path.join(save_path, f"clip_{clip_count:03d}.npy")
            np.save(filename, seq)
            clip_count += 1

            print(f"Saved: {filename}")

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()