import cv2
import numpy as np
import time
from ultralytics import YOLO
from activity_recognition import ActivityRecognizer
from alert_manager import AlertManager

def main():
    # 1. Initialize Models
    print("Loading YOLOv8 Models...")
    pose_model = YOLO("yolov8n-pose.pt")
    # Load Object Detection Model for Weapons/Bags
    # "yolov8n.pt" is small and fast.
    det_model = YOLO("yolov8n.pt") 
    
    # Initialize Alert Manager
    alert_manager = AlertManager()

    # 2. Initialize Webcam
    cap = cv2.VideoCapture(0)
    
    # 3. Initialize Recognition Logic
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    recognizer = ActivityRecognizer(frame_width, frame_height)

    # --- FLASK DASHBOARD THREAD ---
    import threading
    from dashboard.app import app
    from shared_state import frame_state
    
    def run_dashboard():
        try:
            print("Starting Dashboard on http://127.0.0.1:5000")
            # Disable reloader to avoid main thread mess in this setup
            app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False) 
        except Exception as e:
            print(f"Dashboard Error: {e}")

    # Start Dashboard in a daemon thread
    dash_thread = threading.Thread(target=run_dashboard, daemon=True)
    dash_thread.start()
    
    print("Starting Advanced Multi-Person HAR System...")
    print("Dashboard available at: http://127.0.0.1:5000 (Login: admin/admin123)")
    print("Press 'q' to quit.")
    
    # Counter for Frame Skipping (Object Detection is heavy)
    frame_count = 0
    OBJ_DET_INTERVAL = 5 # Run object detection every 5 frames
    last_det_results = None # Store last result to draw in between frames
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam.")
            break
        
        frame_count += 1
        
        # --- 1. POSE ESTIMATION (Every Frame) ---
        pose_results = pose_model.track(frame, persist=True, verbose=False, conf=0.5)
        
        # --- 2. OBJECT DETECTION (Interval) ---
        if frame_count % OBJ_DET_INTERVAL == 0:
            # Detect objects (track=True for bag ID persistence)
            det_results = det_model.track(frame, persist=True, verbose=False, conf=0.4) 
            last_det_results = det_results[0]
        
        # --- 3. GLOBAL ANOMALIES ---
        # Check for Panic, Weapons, Bags using latest object data
        global_alerts = recognizer.process_global_anomalies(last_det_results)
        
        # Trigger Alerts for Global Anomalies
        for alert_obj in global_alerts:
             alert_manager.trigger(alert_obj)

        # --- VISUALIZATION ---
        annotated_frame = frame.copy() 
        
        # Draw Pose first
        annotated_frame = pose_results[0].plot()
        
        # Draw Objects if any dangerous ones found (simplified viz)
        if last_det_results:
             pass

        # Draw Global Alerts
        y_alert = 40
        for alert_obj in global_alerts:
             msg = alert_obj['msg']
             score = alert_obj['score']
             
             color = (0, 0, 255) # Red
             if score < 80: color = (0, 140, 255) # Orange
             if score < 50: color = (0, 255, 255) # Yellow
             
             cv2.putText(annotated_frame, f"{msg} ({score})", (10, y_alert), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
             y_alert += 35

        # --- PROCESS PEOPLE ---
        if pose_results[0].keypoints is not None and pose_results[0].boxes.id is not None:
             keypoints_all = pose_results[0].keypoints.xy.cpu().numpy()
             ids = pose_results[0].boxes.id.int().cpu().tolist()
             boxes = pose_results[0].boxes.xyxy.cpu().numpy()
             
             for i, person_id in enumerate(ids):
                 kps = keypoints_all[i]
                 box = boxes[i]
                 
                 # Run Logic
                 status, color, risk_obj = recognizer.process_person(person_id, kps)
                 
                 # Trigger Alerts for Personal Anomalies
                 if risk_obj:
                      alert_manager.trigger(risk_obj)
                 
                 # Draw Status
                 x1, y1, x2, y2 = map(int, box)
                 cv2.putText(annotated_frame, f"ID {person_id}: {status}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            
                 # Draw Loitering Timer if active
                 state = recognizer.get_person_state(person_id)
                 if state['loiter_start_time'] is not None:
                      elapsed = time.time() - state['loiter_start_time']
                      if elapsed > 1.0:
                           cv2.putText(annotated_frame, f"Static: {elapsed:.1f}s", (x1, y1 - 30), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # --- UPDATE SHARED FRAME FOR DASHBOARD ---
        frame_state.update_frame(annotated_frame)

        cv2.imshow('Advanced HAR System', annotated_frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
