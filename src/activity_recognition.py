import numpy as np
import time
from collections import deque

class ActivityRecognizer:
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # State tracking
        self.people_states = {}
        self.bag_states = {} # {bag_id: {start_time, last_pos}}
        
        # Thresholds
        self.FIGHT_THRESHOLD = 0.05
        self.RUN_THRESHOLD = 0.08
        self.WALK_THRESHOLD = 0.01
        
        self.LOITER_TIME_THRESH = 10.0 
        self.LOITER_DIST_THRESH = 50.0 
        self.PERSISTENCE_THRESHOLD = 3
        self.PHONE_DIST_THRESH = 0.15
        
        # New Abnormal Thresholds
        self.PANIC_SPEED_THRESH = 0.1 # Avg speed of all people
        self.BAG_ABANDON_TIME = 10.0 # Seconds before flagging abandoned
        self.BAG_OWNER_DIST = 150.0 # Pixel distance to consider "owned"
        self.WEAPONS = ['knife', 'baseball bat', 'scissors', 'pistol', 'rifle', 'gun']
        self.BAGS = ['backpack', 'suitcase', 'handbag']

    def get_person_state(self, person_id):
        if person_id not in self.people_states:
            self.people_states[person_id] = {
                'velocity_history': deque(maxlen=5),
                'prev_keypoints': None,
                'prev_time': time.time(),
                'loiter_start_time': None,
                'loiter_start_pos': None,
                'frame_window': deque(maxlen=10),
                'current_state': "Normal",
                'last_pos': None,
                'current_speed': 0
            }
        return self.people_states[person_id]
        
    def _get_keypoint_norm(self, keypoints, idx):
        x, y = keypoints[idx][:2]
        return np.array([x / self.frame_width, y / self.frame_height])
        
    def _get_keypoint_pixel(self, keypoints, idx):
        return keypoints[idx][:2]

    # --- ACTION PRIMITIVES ---

    def check_phone_call(self, keypoints):
        l_ear = self._get_keypoint_norm(keypoints, 3)
        r_ear = self._get_keypoint_norm(keypoints, 4)
        l_wrist = self._get_keypoint_norm(keypoints, 9)
        r_wrist = self._get_keypoint_norm(keypoints, 10)
        
        dists = [
            np.linalg.norm(l_wrist - l_ear),
            np.linalg.norm(l_wrist - r_ear),
            np.linalg.norm(r_wrist - l_ear),
            np.linalg.norm(r_wrist - r_ear)
        ]
        
        if min(dists) < self.PHONE_DIST_THRESH:
            return True
        return False

    def check_posture(self, keypoints):
        l_hip = self._get_keypoint_pixel(keypoints, 11)
        r_hip = self._get_keypoint_pixel(keypoints, 12)
        hip_y = (l_hip[1] + r_hip[1]) / 2
        
        l_knee = self._get_keypoint_pixel(keypoints, 13)
        r_knee = self._get_keypoint_pixel(keypoints, 14)
        knee_y = (l_knee[1] + r_knee[1]) / 2
        
        l_ankle = self._get_keypoint_pixel(keypoints, 15)
        r_ankle = self._get_keypoint_pixel(keypoints, 16)
        ankle_y = (l_ankle[1] + r_ankle[1]) / 2
        
        thigh_len = abs(knee_y - hip_y)
        shins_len = abs(ankle_y - knee_y)
        
        if shins_len == 0: return "Standing"
        
        ratio = thigh_len / shins_len
        if ratio < 0.65:
            return "Sitting"
        return "Standing"

    def calculate_movement(self, keypoints, state):
        curr_time = time.time()
        prev_time = state['prev_time']
        dt = curr_time - prev_time
        
        curr_pos = (self._get_keypoint_norm(keypoints, 11) + self._get_keypoint_norm(keypoints, 12)) / 2
        
        speed = 0
        if state['last_pos'] is not None and dt > 0:
            dist = np.linalg.norm(curr_pos - state['last_pos'])
            speed = dist / dt
            
        state['last_pos'] = curr_pos
        state['prev_time'] = curr_time
        state['current_speed'] = speed
        
        if speed > self.RUN_THRESHOLD:
            return "Running", speed
        elif speed > self.WALK_THRESHOLD:
            return "Walking", speed
        else:
            return "Static", speed

    # --- ABNORMAL LOGIC ---
    
    def detect_fall(self, keypoints):
        shoulders_y = (keypoints[5][1] + keypoints[6][1]) / 2
        hips_y = (keypoints[11][1] + keypoints[12][1]) / 2
        width = abs(keypoints[5][0] - keypoints[6][0])
        height = abs(shoulders_y - hips_y) * 2 
        
        if width > height * 1.5:
            return True
        return False

    def detect_fighting(self, keypoints, state):
        current_speed = state['velocity_history'][-1] if state['velocity_history'] else 0
        if current_speed > self.FIGHT_THRESHOLD * 1.5:
               return True
        return False

    def detect_loitering(self, keypoints, state):
        curr_pos = (self._get_keypoint_pixel(keypoints, 11) + self._get_keypoint_pixel(keypoints, 12))/2
        if state['loiter_start_time'] is None:
            state['loiter_start_time'] = time.time()
            state['loiter_start_pos'] = curr_pos
            return False
            
        dist = np.linalg.norm(curr_pos - state['loiter_start_pos'])
        if dist > self.LOITER_DIST_THRESH:
            state['loiter_start_time'] = time.time()
            state['loiter_start_pos'] = curr_pos
            return False
        else:
            if (time.time() - state['loiter_start_time']) > self.LOITER_TIME_THRESH:
                return True
        return False

    # --- ADVANCED GLOBAL ANOMALIES ---

    def process_global_anomalies(self, detected_objects_result):
        """
        Check for Panic, Weapons, Abandoned Bags.
        detected_objects_result: List of (box, cls, conf, id) from YOLO Object Detection
        """
        alerts = []
        
        # 1. Panic / Stampede
        # Calculate avg speed of all active people
        speeds = [p['current_speed'] for p in self.people_states.values() if (time.time() - p['prev_time']) < 1.0]
        if len(speeds) > 2: # Need at least 3 people
            avg_speed = sum(speeds) / len(speeds)
            if avg_speed > self.PANIC_SPEED_THRESH: # e.g., > 0.1 (Running is 0.08)
                alerts.append("CRITICAL: PANIC / STAMPEDE DETECTED")

        # 2. Objects (Weapons & Bags)
        current_bag_ids = []
        
        if detected_objects_result:
            boxes = detected_objects_result.boxes.xyxy.cpu().numpy()
            classes = detected_objects_result.boxes.cls.cpu().numpy()
            names = detected_objects_result.names
            ids = detected_objects_result.boxes.id
            if ids is not None:
                ids = ids.cpu().numpy()
            else:
                ids = [-1] * len(boxes) # No tracking for objects -> simplified logic
            
            for i, cls in enumerate(classes):
                obj_name = names[int(cls)]
                obj_id = int(ids[i]) if ids is not None else -1
                box = boxes[i]
                
                # A. WEAPONS
                if obj_name in self.WEAPONS:
                    alerts.append(f"DANGER: WEAPON DETECTED ({obj_name.upper()})")
                    
                # B. ABANDONED BAGS
                if obj_name in self.BAGS and obj_id != -1: # Only works with tracking
                    current_bag_ids.append(obj_id)
                    center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
                    
                    if obj_id not in self.bag_states:
                        self.bag_states[obj_id] = {'start_time': time.time(), 'last_pos': center}
                    
                    # Check if stationary
                    b_state = self.bag_states[obj_id]
                    dist_moved = np.linalg.norm(center - b_state['last_pos'])
                    
                    if dist_moved < 30: # Stationary threshold
                         # Check distance to nearest person
                         min_dist = float('inf')
                         for pid, p_state in self.people_states.items():
                             if p_state['last_pos'] is not None:
                                 # p_state['last_pos'] is normalized! object box is pixels!
                                 # Convert p_state to pixels
                                 p_px = p_state['last_pos'] * [self.frame_width, self.frame_height]
                                 d = np.linalg.norm(center - p_px)
                                 if d < min_dist: min_dist = d
                         
                         if min_dist > self.BAG_OWNER_DIST: # Far from anyone
                              if (time.time() - b_state['start_time']) > self.BAG_ABANDON_TIME:
                                   alerts.append(f"SUSPICIOUS: ABANDONED {obj_name.upper()}")
                    else:
                         # Moved, reset timer
                         b_state['start_time'] = time.time()
                         b_state['last_pos'] = center
                         
        # Cleanup missing bags
        # (Optional: remove IDs not seen for a while)
        
        return list(set(alerts)) # Unique alerts

    # --- MAIN PROCESS ---

    def process_person(self, person_id, keypoints):
        state = self.get_person_state(person_id)
        
        move_type, speed = self.calculate_movement(keypoints, state)
        state['velocity_history'].append(speed)
        posture = self.check_posture(keypoints)
        is_phone = self.check_phone_call(keypoints)
        
        abnormal = None
        if self.detect_fall(keypoints):
            abnormal = "Fall"
        elif self.detect_fighting(keypoints, state): 
             if move_type != "Running": 
                 abnormal = "Fighting"
        elif self.detect_loitering(keypoints, state):
             abnormal = "Loitering"
             
        final_label = "Normal"
        color = (0, 255, 0)
        
        if abnormal:
            final_label = abnormal
            if abnormal == "Fall": color = (0, 0, 255)
            elif abnormal == "Fighting": color = (0, 140, 255)
            elif abnormal == "Loitering": color = (0, 255, 255)
            output = f"ABNORMAL: {final_label}"
        else:
            if is_phone:
                label = "On Phone"
            elif move_type == "Running":
                label = "Running"
            elif move_type == "Walking":
                label = "Walking"
            elif posture == "Sitting":
                label = "Sitting"
            else:
                label = "Standing"
            output = f"{label}"
            
        state['frame_window'].append(output)
        
        scan_abnormal = [x for x in state['frame_window'] if "ABNORMAL" in x]
        if scan_abnormal:
             output = scan_abnormal[-1]
             if "Fall" in output: color = (0, 0, 255)
             elif "Fighting" in output: color = (0, 140, 255)
             elif "Loitering" in output: color = (0, 255, 255)
        else:
             from collections import Counter
             c = Counter(state['frame_window'])
             output = c.most_common(1)[0][0]
             
        return output, color
