# test_pose.py
import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(results):
    if results.pose_landmarks is None:
        return np.zeros(33*4, dtype=np.float32)
    kp = []
    for lm in results.pose_landmarks.landmark:
        kp.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(kp, dtype=np.float32)

cap = cv2.VideoCapture(0)  # change 0 -> 1 if your camera is different index
if not cap.isOpened():
    print("ERROR: Cannot open camera. Try changing the index (0 -> 1) or check permissions.")
    exit()

print("Camera opened. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Frame not received.")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # Example: print length of keypoints vector once per second
    keypoints = extract_keypoints(results)
    cv2.putText(frame, f"KP len: {keypoints.size}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("HAR Test - Press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
