import tkinter as tk
from tkinter import font
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
import os, pickle, time
from datetime import datetime
from collections import deque

# ---------------- Configuration ----------------
VIDEO_SOURCE = 0
ATTENDANCE_FILE = "attendance.csv"
DB_PATH = "images_db"

# ---------------- Load Models ----------------
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read('lbph_model.yml')
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    with open('id_map.pickle', 'rb') as f:
        id_map = pickle.load(f)
except Exception as e:
    print(f" Error loading models: {e}")
    exit()

# ---------------- Global Variables ----------------
video_running = False
video_capture = None
logged_names = set()
capturing = False
capture_count = 0

# Tracking / Smoothing
TRACKERS = []
MAX_TRACKER_AGE = 1.0
MATCH_DIST = 80
RECOG_REQUIRED = 5
MIN_FACE_SIZE = 80      # Ignore small faces
CAPTURE_TARGET = 100     # Capture 100 varied images

# ---------------- Helper Functions ----------------
# ... log_attendance, get_images_and_labels, run_training, ...
# ... start_capture_mode, start_video, stop_video ...
def log_attendance(name):
    if name in logged_names:
        return
    now = datetime.now()
    date_str, time_str = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
    try:
        df = pd.read_csv(ATTENDANCE_FILE)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df = pd.concat([df, pd.DataFrame([{"Name": name, "Date": date_str, "Time": time_str}])],
                   ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)
    logged_names.add(name)
    status_label.config(text=f" Logged: {name} at {time_str}")

def get_images_and_labels(path):
    face_samples, ids, id_map_local, label_id = [], [], {}, 0
    for person_name in sorted(os.listdir(path)):
        person_path = os.path.join(path, person_name)
        if not os.path.isdir(person_path):
            continue
        id_map_local[label_id] = person_name
        
        image_count = 0 # <-- For balanced dataset
        
        for img_name in os.listdir(person_path):
            if image_count >= CAPTURE_TARGET: # Use same limit
                break 
            try:
                pil_image = Image.open(os.path.join(person_path, img_name)).convert('L')
                img_numpy = np.array(pil_image, 'uint8')
                faces = detector.detectMultiScale(img_numpy)
                
                for (x, y, w, h) in faces:
                    face_crop = img_numpy[y:y+h, x:x+w]
                    face_equalized = cv2.equalizeHist(face_crop)
                    face_resized = cv2.resize(face_equalized, (200, 200))
                    face_samples.append(face_resized)
                    ids.append(label_id)
                    image_count += 1
            except:
                continue
        label_id += 1
    return face_samples, ids, id_map_local

def run_training():
    global recognizer, id_map
    status_label.config(text=" Training model... Please wait.")
    root.update_idletasks()
    
    faces, ids, new_id_map = get_images_and_labels(DB_PATH) 
    
    if not faces:
        status_label.config(text=" No faces found.")
        return
    recognizer.train(faces, np.array(ids))
    recognizer.save('lbph_model.yml')
    id_map = new_id_map
    with open('id_map.pickle', 'wb') as f:
        pickle.dump(id_map, f)
    status_label.config(text=" Re-trained successfully!")

def start_capture_mode():
    global capturing, capture_count
    name = enroll_name_entry.get().strip()
    if not name:
        status_label.config(text=" Enter a name first.")
        return
    person_path = os.path.join(DB_PATH, name)
    if not os.path.exists(person_path):
        os.makedirs(person_path)
    capturing, capture_count = True, 0
    status_label.config(text=f" Capturing images for {name}...")

def start_video():
    global video_running, video_capture, TRACKERS
    if video_running: return
    video_capture = cv2.VideoCapture(VIDEO_SOURCE)
    if not video_capture.isOpened():
        status_label.config(text=" Cannot open webcam.")
        return
    video_running = True
    TRACKERS = [] 
    start_button.config(state=tk.DISABLED)
    stop_button.config(state=tk.NORMAL)
    status_label.config(text="Camera ON")
    update_frame()

def stop_video():
    global video_running, video_capture
    if not video_running: return
    video_running = False
    if video_capture: video_capture.release()
    start_button.config(state=tk.NORMAL)
    stop_button.config(state=tk.DISABLED)
    video_label.config(image='')
    status_label.config(text="Camera OFF.")

# ---------------- Main Recognition Loop ----------------
def update_frame():
    if not video_running:
        return

    ret, frame = video_capture.read()
    if not ret:
        return stop_video()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)
    now_ts = time.time()

    for tr in TRACKERS:
        tr['seen'] = False

    global capturing, capture_count
    for (x, y, w, h) in faces:
        
        if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
            continue

        cx, cy = x + w // 2, y + h // 2
        
        face_roi = gray[y:y+h, x:x+w]
        
        # --- LIVENESS CHECK #1: Brightness/Contrast ---
        # A phone screen will be too bright or have no contrast
        mean_intensity = np.mean(face_roi)
        contrast = np.std(face_roi)
        
        is_live_texture = True
        if contrast < 25 or mean_intensity > 200:
             is_live_texture = False
        # --- End Liveness Check 1 ---
        
        face_equalized = cv2.equalizeHist(face_roi)
        face_resized = cv2.resize(face_equalized, (200, 200))

        # --- Tracker match ---
        matched, best_d = None, None
        for tr in TRACKERS:
            tx, ty = tr['center']
            d = ((tx - cx)**2 + (ty - cy)**2)**0.5
            if best_d is None or d < best_d:
                best_d, matched = d, tr
                
        if matched is None or best_d > MATCH_DIST:
            tr = {'center': (cx, cy), 'last_seen': now_ts, 'seen': True,
                  'buffer': deque(maxlen=RECOG_REQUIRED),
                  'conf_buffer': deque(maxlen=RECOG_REQUIRED),
                  'accepted_name': None,
                  'last_center': (cx, cy), # For motion check
                  'still_frames': 0}       # For motion check
            TRACKERS.append(tr)
        else:
            tr = matched
            tr['center'] = (cx, cy)
            tr['last_seen'] = now_ts
            tr['seen'] = True

        # --- LIVENESS CHECK #2: Motion ---
        # Check how much the face center has moved
        movement = ((cx - tr['last_center'][0])**2 + (cy - tr['last_center'][1])**2)**0.5
        tr['last_center'] = (cx, cy)
        
        if movement < 2.0: # If moved less than 2 pixels
            tr['still_frames'] = tr.get('still_frames', 0) + 1
        else:
            tr['still_frames'] = 0 # Reset
            
        is_live_motion = True
        if tr['still_frames'] > 15: # If still for 15 frames (0.5 sec)
            is_live_motion = False
        # --- End Liveness Check 2 ---

        # --- Capture Mode ---
        if capturing:
            # (No liveness check needed during capture)
            name = enroll_name_entry.get().strip()
            file_path = os.path.join(DB_PATH, name, f"{name}_{capture_count}.jpg")
            cv2.imwrite(file_path, face_resized) 
            capture_count += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            status_label.config(text=f"📸 Capturing {capture_count}/{CAPTURE_TARGET}")
            if capture_count >= CAPTURE_TARGET:
                capturing = False
                enroll_name_entry.delete(0, tk.END)
                status_label.config(text=" Capture complete! Click 'Re-Train Model'.")
            continue

        # --- Recognition ---
        
        # If either liveness check fails, skip recognition
        if not is_live_texture or not is_live_motion:
            tr['accepted_name'] = "LIVENESS_FAIL"
            conf = 0
            name = "Unknown"
        else:
            try:
                pred_id, conf = recognizer.predict(face_resized)
                threshold = 55 # Your strict threshold
                
                if conf < threshold:
                    name = id_map.get(pred_id, "Unknown")
                else:
                    name = "Unknown"
            except Exception:
                name, conf = "Unknown", 100.0

        # Stabilize
        tr['buffer'].append(name)
        if len(tr['buffer']) == RECOG_REQUIRED:
            most_common = max(set(tr['buffer']), key=tr['buffer'].count)
            if tr['buffer'].count(most_common) >= 3: # Majority vote
                tr['accepted_name'] = most_common
            
        # Draw
        display_name = tr['accepted_name'] if tr.get('accepted_name') else "Detecting..."
        
        # Set box color based on status
        if display_name == "LIVENESS_FAIL":
            color = (255, 0, 255) # Purple for spoof
            display_name = "Spoof Detected"
        elif display_name == "Unknown":
            color = (0, 0, 255) # Red
        elif display_name == "Detecting...":
            color = (0, 165, 255) # Orange
        else:
            color = (0, 255, 0) # Green
            
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, display_name, (x+5, y-5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 1)
        cv2.putText(frame, f"{int(conf)}", (x+5, y+h-5), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,0), 1)

        # Log (only if accepted and not a blocked name)
        if tr.get('accepted_name') and tr['accepted_name'] not in ["Unknown", "Detecting...", None, "LIVENESS_FAIL"]:
            log_attendance(tr['accepted_name'])

    TRACKERS[:] = [t for t in TRACKERS if (now_ts - t['last_seen']) <= MAX_TRACKER_AGE]

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tk = ImageTk.PhotoImage(Image.fromarray(img))
    video_label.imgtk = img_tk
    video_label.config(image=img_tk)
    video_label.after(10, update_frame)

# ---------------- GUI ----------------
def on_closing():
    stop_video()
    root.destroy()

root = tk.Tk()
root.title("Face Recognition Attendance - Vedansh Gupta 23BIT0236")
root.geometry("800x700")

title_font = font.Font(family='Helvetica', size=16, weight='bold')
tk.Label(root, text="Face Recognition Attendance System", font=title_font, pady=10).pack()

video_label = tk.Label(root)
video_label.pack()

status_label = tk.Label(root, text="Press 'Start Camera' to begin", bd=1, relief=tk.SUNKEN, anchor=tk.W)
status_label.pack(side=tk.BOTTOM, fill=tk.X)

button_frame = tk.Frame(root)
button_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)

start_button = tk.Button(button_frame, text="Start Camera", command=start_video, width=15)
start_button.pack(side=tk.LEFT, expand=True, padx=20)

stop_button = tk.Button(button_frame, text="Stop Camera", command=stop_video, width=15, state=tk.DISABLED)
stop_button.pack(side=tk.RIGHT, expand=True, padx=20)

enroll_frame = tk.Frame(root, bd=2, relief=tk.RIDGE)
enroll_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5, ipady=5)

tk.Label(enroll_frame, text="New Person Name:").pack(side=tk.LEFT, padx=5)
enroll_name_entry = tk.Entry(enroll_frame)
enroll_name_entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
tk.Button(enroll_frame, text="Start Capture", command=start_capture_mode).pack(side=tk.LEFT, padx=10)
tk.Button(enroll_frame, text="Re-Train Model", command=run_training).pack(side=tk.LEFT, padx=10)

root.protocol("WM_DELETE_WINDOW", on_closing)
root.mainloop()