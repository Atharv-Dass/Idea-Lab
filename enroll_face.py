import cv2
import os
import time
import sys
import numpy as np
from deepface import DeepFace

KNOWN_FACES_DB = "known_faces"
FACE_MODEL_NAME = "Facenet512"
FACE_DETECTOR_BACKEND = "opencv"

if len(sys.argv) < 2:
    print("Usage: python enroll_face.py <person_name>")
    sys.exit(1)

person_name = sys.argv[1].strip()
save_dir = os.path.join(KNOWN_FACES_DB, person_name)
os.makedirs(save_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

if not cap.isOpened():
    print("Error: Could not open webcam.")
    sys.exit(1)

def clear_deepface_cache():
    if not os.path.exists(KNOWN_FACES_DB):
        return
    for file_name in os.listdir(KNOWN_FACES_DB):
        if file_name.endswith(".pkl"):
            try:
                os.remove(os.path.join(KNOWN_FACES_DB, file_name))
            except Exception:
                pass

def rebuild_face_cache():
    try:
        print("[FACE DB] Rebuilding DeepFace cache...")
        dummy = np.zeros((224, 224, 3), dtype=np.uint8)
        DeepFace.find(
            img_path=dummy,
            db_path=KNOWN_FACES_DB,
            model_name=FACE_MODEL_NAME,
            detector_backend=FACE_DETECTOR_BACKEND,
            enforce_detection=False,
            silent=True
        )
        print("[FACE DB] Cache ready.")
    except Exception as e:
        print(f"[FACE DB WARNING] Cache rebuild issue: {e}")

countdown_start = None
captured = 0
max_images = 20
capture_interval = 0.2
last_capture_time = 0

box_w, box_h = 220, 220

print(f"Enrollment started for: {person_name}")
print("Place your face inside the box. Press q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    h, w = frame.shape[:2]
    box_x1 = (w - box_w) // 2
    box_y1 = (h - box_h) // 2
    box_x2 = box_x1 + box_w
    box_y2 = box_y1 + box_h

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

    face_inside = False
    best_face = None
    best_area = 0

    for (x, y, fw, fh) in faces:
        cx = x + fw // 2
        cy = y + fh // 2
        area = fw * fh
        if box_x1 < cx < box_x2 and box_y1 < cy < box_y2:
            if area > best_area:
                best_area = area
                best_face = (x, y, fw, fh)
                face_inside = True

    guide_color = (0, 255, 0) if face_inside else (0, 165, 255)
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), guide_color, 2)

    if best_face is not None:
        x, y, fw, fh = best_face
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 0, 0), 2)

    if face_inside:
        if countdown_start is None:
            countdown_start = time.time()

        elapsed = time.time() - countdown_start

        if elapsed < 3:
            remaining = max(1, 3 - int(elapsed))
            cv2.putText(frame, f"Hold still... {remaining}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            now = time.time()
            if best_face is not None and captured < max_images and (now - last_capture_time) >= capture_interval:
                x, y, fw, fh = best_face
                pad = 25
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + fw + pad)
                y2 = min(h, y + fh + pad)
                face_crop = frame[y1:y2, x1:x2]
                img_path = os.path.join(save_dir, f"{person_name}_{captured + 1:02d}.jpg")
                cv2.imwrite(img_path, face_crop)
                captured += 1
                last_capture_time = now

            cv2.putText(frame, f"Capturing... {captured}/{max_images}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        countdown_start = None
        cv2.putText(frame, "Place face inside box", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

    cv2.imshow("Face Enrollment", frame)

    if captured >= max_images:
        print(f"Saved {captured} images to {save_dir}")
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if captured > 0:
    clear_deepface_cache()
    rebuild_face_cache()