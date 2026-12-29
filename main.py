import cv2
from ultralytics import YOLO
import time
import os
from datetime import datetime

# --- 1. CONFIGURATION ---
model_path = 'runs/detect/train/weights/best.pt'
save_folder = "Violations_Evidence"

# Mac built-in webcam ke liye 0 rakhein; kisi recorded video par test karne ke liye 'traffic.mp4' likhein
VIDEO_SOURCE = 0

os.makedirs(save_folder, exist_ok=True)

# --- 2. MODEL CHECK & LOAD ---
if not os.path.exists(model_path):
    print(f"ERROR: Model file nahi mili yahan par: {model_path}")
    print("Pehle train.py run karein taake best.pt generate ho.")
    exit()

print("Model load ho raha hai...")
model = YOLO(model_path)
print("Model ki Classes:", model.names)  # Terminal mein exact class names dikhayega

# --- 3. CAMERA / VIDEO START ---
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"ERROR: Camera ya video source ({VIDEO_SOURCE}) open nahi ho saka!")
    print("Mac Settings > Privacy & Security > Camera mein VS Code ko permission dein.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("SYSTEM READY. Band karne ke liye 'q' dabayein.")

last_save_time = 0
cooldown_seconds = 3

while True:
    success, frame = cap.read()
    if not success:
        print("Video khatam ho gayi ya camera frame nahi mila.")
        break

    results = model(frame, stream=True, conf=0.5, verbose=False)
    violation_detected = False

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            raw_name = model.names[cls]
            conf = float(box.conf[0])

            # Naam ko normalize karein taake 'Without Helmet', 'no-helmet', 'No_Helmet' sab kaam karein
            clean_name = raw_name.lower().replace('-', ' ').replace('_', ' ')

            if 'without' in clean_name or 'no helmet' in clean_name:
                color = (0, 0, 255)  # RED (Violation)
                label = f"NO HELMET ({int(conf*100)}%)"
                violation_detected = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.rectangle(frame, (x1, max(0, y1 - 30)), (x2, y1), color, cv2.FILLED)
                cv2.putText(frame, label, (x1 + 5, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            elif 'helmet' in clean_name:
                color = (0, 255, 0)  # GREEN (Safe)
                label = f"HELMET ({int(conf*100)}%)"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            elif 'plate' in clean_name:
                color = (255, 200, 0)  # CYAN/BLUE (Number Plate)
                label = f"PLATE ({int(conf*100)}%)"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # --- 4. SAVE EVIDENCE ---
    if violation_detected:
        current_time = time.time()
        if current_time - last_save_time > cooldown_seconds:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filename = os.path.join(save_folder, f"Violation_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"EVIDENCE SAVED: {filename}")
            last_save_time = current_time

    # Agar abhi-abhi evidence save hua hai to 1 second tak screen par dikhayein
    if time.time() - last_save_time < 1.0 and last_save_time != 0:
        cv2.putText(frame, "EVIDENCE SAVED!", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Smart Helmet & Plate Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()