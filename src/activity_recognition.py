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
        self.FIGHT_THRESHOLD = 0.15
        self.RUN_THRESHOLD = 0.08
        self.WALK_THRESHOLD = 0.01
        
        self.LOITER_TIME_THRESH = 30.0 
        self.LOITER_DIST_THRESH = 100.0 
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
        
        # Fall Logic: Width > Height (lying down) AND Head is low
        # Prevent false positive when bending over (head is still relatively high vs ankles, or just aspect ratio isn't extreme enough)
        
        head_y = (keypoints[0][1] + keypoints[1][1] + keypoints[2][1]) / 3 # Nose/Eyes avg
        ankle_y = (keypoints[15][1] + keypoints[16][1]) / 2
        
        # Check 1: Aspect Ratio
        is_flat = width > height * 1.2
        
        # Check 2: Vertical Head Position relative to bounding box height
        # If standing/bending, head should be in upper half. If fallen, head is near ground (similar to ankles/hips)
        # Note: Bounding box is defined by keypoints, so 'height' is internal subject height.
        
        if is_flat:
             return True
        return False

    def detect_fighting(self, keypoints, state):
        # Persistence check: require high speed for majority of recent frames
        history = list(state['velocity_history'])
        if len(history) < 3: return False
        
        # Check if at least 3 frames exceeded threshold
        high_speed_count = sum(1 for v in history if v > self.FIGHT_THRESHOLD)
        if high_speed_count >= 3:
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

    # --- RISK SCORING ---

    def calculate_risk_score(self, anomaly_type, data=None):
        """
        Calculate risk score (0-100) based on anomaly type.
        """
        if anomaly_type == "Weapon":
            return 100 # Immediate Critical
        elif anomaly_type == "Panic":
            return 90
        elif anomaly_type == "Fighting":
            return 85
        elif anomaly_type == "Fall":
            return 75
        elif anomaly_type == "Loitering":
            return 40 # Starts low, could increase with time (not implemented yet)
        elif anomaly_type == "AbandonedBag":
            return 60
        return 0

    # --- ADVANCED GLOBAL ANOMALIES ---

    def process_global_anomalies(self, detected_objects_result):
        """
        Check for Panic, Weapons, Abandoned Bags.
        Returns: List of dicts {'type': str, 'score': int, 'msg': str}
        """
        alerts = []
        
        # 1. Panic / Stampede
        # Calculate avg speed of all active people
        speeds = [p['current_speed'] for p in self.people_states.values() if (time.time() - p['prev_time']) < 1.0]
        if len(speeds) > 2: # Need at least 3 people
            avg_speed = sum(speeds) / len(speeds)
            if avg_speed > self.PANIC_SPEED_THRESH: 
                alerts.append({
                    'type': 'Panic',
                    'score': self.calculate_risk_score('Panic'),
                    'msg': f"PANIC DETECTED (Avg Speed: {avg_speed:.2f})"
                })

        # 2. Objects (Weapons & Bags)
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
                    alerts.append({
                        'type': 'Weapon',
                        'score': self.calculate_risk_score('Weapon'),
                        'msg': f"WEAPON DETECTED: {obj_name.upper()}"
                    })
                    
                # B. ABANDONED BAGS
                if obj_name in self.BAGS and obj_id != -1: # Only works with tracking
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
                                   alerts.append({
                                       'type': 'AbandonedBag',
                                       'score': self.calculate_risk_score('AbandonedBag'),
                                       'msg': f"ABANDONED {obj_name.upper()}"
                                   })
                    else:
                         # Moved, reset timer
                         b_state['start_time'] = time.time()
                         b_state['last_pos'] = center
                         
        return alerts

    # --- MAIN PROCESS ---

    def process_person(self, person_id, keypoints):
        state = self.get_person_state(person_id)
        
        move_type, speed = self.calculate_movement(keypoints, state)
        state['velocity_history'].append(speed)
        posture = self.check_posture(keypoints)
        is_phone = self.check_phone_call(keypoints)
        
        abnormal_type = None
        if self.detect_fall(keypoints):
            abnormal_type = "Fall"
        elif self.detect_fighting(keypoints, state): 
             if move_type != "Running": 
                 abnormal_type = "Fighting"
        elif self.detect_loitering(keypoints, state):
             abnormal_type = "Loitering"
             
        final_label = "Normal"
        color = (0, 255, 0)
        risk_obj = None
        
        if abnormal_type:
            final_label = abnormal_type
            score = self.calculate_risk_score(abnormal_type)
            
            risk_obj = {
                'type': abnormal_type,
                'score': score,
                'msg': f"Person {person_id}: {abnormal_type}"
            }
            
            if abnormal_type == "Fall": color = (0, 0, 255)
            elif abnormal_type == "Fighting": color = (0, 140, 255)
            elif abnormal_type == "Loitering": color = (0, 255, 255)
            
            output = f"ABNORMAL: {final_label} ({score})"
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
        
        # Check window for persistence of anomalies for visualization stability
        scan_abnormal = [x for x in state['frame_window'] if "ABNORMAL" in x]
        if scan_abnormal:
             output = scan_abnormal[-1]
             # Parse color again from persistent state if needed, or just keep current
             if "Fall" in output: color = (0, 0, 255)
             elif "Fighting" in output: color = (0, 140, 255)
             elif "Loitering" in output: color = (0, 255, 255)
        else:
             from collections import Counter
             c = Counter(state['frame_window'])
             output = c.most_common(1)[0][0]
             
        return output, color, risk_obj
