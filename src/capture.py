# src/capture.py
import cv2
import os
import time
import numpy as np
from collections import deque
from pose_extractor import PoseExtractor

# Config
OUT_DIR = "../data"
RAW_VID_DIR = os.path.join(OUT_DIR, "raw_videos")        # will contain label subfolders
KEYPOINT_DIR = os.path.join(OUT_DIR, "keypoints")
FPS = 15
FRAME_SIZE = (640, 480)   # width, height - choose smaller for speed

os.makedirs(RAW_VID_DIR, exist_ok=True)
os.makedirs(KEYPOINT_DIR, exist_ok=True)

def make_writer(out_path, fps, frame_size):
    # uses MJPG codec for portability
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
    return writer

def prompt_label():
    label = input("Enter label for this clip (e.g., normal / suspicious_fall / suspicious_fight): ").strip()
    if label == "":
        label = "unlabeled"
    label_dir = os.path.join(RAW_VID_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    return label, label_dir

def timestamp_str():
    return time.strftime("%Y%m%d_%H%M%S")

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])

    pose = PoseExtractor()
    recording = False
    writer = None
    kp_list = []
    label = None
    out_video_path = None

    print("Controls: 'r' start/stop recording clip (prompts label). 'q' quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        vis_frame = frame.copy()
        pose.draw_landmarks(vis_frame)

        # show status
        status_text = f"REC" if recording else "LIVE"
        cv2.putText(vis_frame, status_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255) if recording else (0,255,0), 2)

        cv2.imshow("HAR Capture (press q to quit)", vis_frame)
        key = cv2.waitKey(1) & 0xFF

        if recording:
            # write frame
            writer.write(frame)
            # extract keypoints and append
            kp = pose.get_keypoints(frame)
            if kp is None:
                # append zeros if no person detected (keeps length consistent)
                kp = np.zeros((33,3), dtype=float)
            kp_list.append(kp)

        if key == ord('r'):  # toggle recording
            if not recording:
                # start recording
                label, label_dir = prompt_label()
                fname = f"{label}_{timestamp_str()}.mp4"
                out_video_path = os.path.join(label_dir, fname)
                writer = make_writer(out_video_path, FPS, FRAME_SIZE)
                kp_list = []
                recording = True
                print("Started recording ->", out_video_path)
            else:
                # stop recording
                recording = False
                writer.release()
                # save keypoints array as .npy
                if len(kp_list) > 0:
                    kp_arr = np.stack(kp_list, axis=0)   # shape (T, 33, 3)
                    kp_name = os.path.splitext(os.path.basename(out_video_path))[0] + ".npy"
                    kp_path = os.path.join(KEYPOINT_DIR, kp_name)
                    np.save(kp_path, kp_arr)
                    print("Saved keypoints ->", kp_path)
                else:
                    print("No keypoints recorded for this clip.")
                print("Stopped recording.")
                label = None
                writer = None
                kp_list = []

        if key == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    pose.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
